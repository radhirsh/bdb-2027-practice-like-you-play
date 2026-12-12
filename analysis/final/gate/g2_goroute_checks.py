"""GATE checks 1+2 for the go-route primary.
(1) Regular season: rebuild g_top from the goroute cache with and without the REG filter; confirm the frozen sample uses REG.
(2) 2025 grid / comeback drift: x/y extents and start positions of GO_ROUTE_RIGHT and COMEBACK_ROUTE_RIGHT by draft year;
    s vs speed derived from x/y displacement (grid/units invariance) by year; Go-Route Speed distribution by year;
    primary re-run with draft-year fixed effects (HC3 + Freedman-Lane permutation with FE in the reduced model);
    and with the go speed recomputed from x/y displacement instead of the s channel.
Output: analysis/final/gate/g2_goroute.txt
"""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
D = 'data/nfl-big-data-bowl-2027/'; OUT = 'analysis/final/gate/'; GR = 'analysis/final/goroute/'
rng = np.random.default_rng(2027)
log = open(OUT + 'g2_goroute.txt', 'w')
def say(*a):
    s = ' '.join(map(str, a)); print(s, flush=True); log.write(s + '\n'); log.flush()
def z(v): return (v - v.mean()) / v.std(ddof=1)
pd.set_option('display.width', 250)
gm = pd.read_csv(D + 'games.csv'); st = gm.set_index('game_id').season_type
W = pd.read_parquet(GR + 'wr_goroute.parquet')

# ---------------- (1) REG
C = pd.read_parquet(GR + 'cache/wr_game_player_play.parquet')
C['st'] = C.game_id.map(st)
say('WR player-plays in cache by season_type:', C.st.value_counts().to_dict())
def gtop(G):
    pg = G.groupby(['nfl_id', 'game_id']).top.max().groupby('nfl_id').agg(['mean', 'size'])
    return pg['mean'].where(pg['size'] >= 5)
g_reg, g_all = gtop(C[C.st == 'REG']), gtop(C)
j = W[['g_top']].join(g_reg.rename('reg')).join(g_all.rename('all')).dropna(subset=['g_top'])
say(f'frozen g_top == REG rebuild: max |diff| {np.nanmax(np.abs(j.g_top - j.reg)):.2e} (n {j.reg.notna().sum()}); '
    f'vs all-games rebuild max |diff| {np.nanmax(np.abs(j.g_top - j["all"])):.3f}')

# ---------------- (2) grid / drift
ct = pd.read_csv(D + 'combine_tracking.csv', usecols=['draft_year', 'event_id', 'nfl_id', 'entity_type', 'time', 'drill_name', 'x', 'y', 's', 'dis'])
ct = ct[(ct.entity_type == 'PLAYER') & ct.drill_name.isin(['GO_ROUTE_RIGHT', 'COMEBACK_ROUTE_RIGHT', 'FORTY_YARD_DASH'])].sort_values(['event_id', 'time'])
rows = []
for (ev, pid, dn, yr), d in ct.groupby(['event_id', 'nfl_id', 'drill_name', 'draft_year'], sort=False):
    x, y, s = d.x.to_numpy(float), d.y.to_numpy(float), d.s.to_numpy(float)
    v = np.r_[np.nan, np.hypot(np.diff(x), np.diff(y)) * 10]          # 10 Hz displacement speed
    s3 = pd.Series(s).rolling(3, center=True, min_periods=1).mean().to_numpy()
    v3 = pd.Series(v).rolling(3, center=True, min_periods=1).mean().to_numpy()
    mv = s3 > 1
    rows.append(dict(event_id=ev, nfl_id=pid, drill=dn, year=yr, x0=x[0], y0=y[0], x1=x[-1], y1=y[-1], xmin=x.min(), xmax=x.max(),
                     ymin=y.min(), ymax=y.max(), s3max=s3.max(), v3max=np.nanmax(v3),
                     ratio_med=np.nanmedian(v[mv] / s[mv]) if mv.sum() > 5 else np.nan,
                     dis_ratio=np.nanmedian(d.dis.to_numpy()[mv] * 10 / s[mv]) if mv.sum() > 5 else np.nan))
E = pd.DataFrame(rows)
E = E[E.s3max <= 12.5]
say('\nPer-attempt field geometry and speed-channel checks, median by drill x year:')
say(E.groupby(['drill', 'year'])[['x0', 'y0', 'x1', 'y1', 'xmin', 'xmax', 'ymin', 'ymax', 's3max', 'v3max', 'ratio_med', 'dis_ratio']].median().round(2).to_string())
say('(ratio_med = displacement speed / s on moving frames; dis_ratio = dis*10 / s)')
GOv = E[E.drill == 'GO_ROUTE_RIGHT'].groupby('nfl_id').v3max.max().rename('go_xy')
W = W.join(GOv)
say('\nGo-Route Speed (s channel, best rep) by draft year (all WRs with a go rep):')
say(W.dropna(subset=['go']).groupby('draft_year').go.describe().round(2).to_string())
k = W.dropna(subset=['go']); groups = [g.go.to_numpy() for _, g in k.groupby('draft_year')]
say('Kruskal-Wallis across years p = %.3f; ANOVA p = %.3f' % (stats.kruskal(*groups).pvalue, stats.f_oneway(*groups).pvalue))
say('r(go from s, go from x/y displacement) = %.3f (n %d)' % (k[['go', 'go_xy']].dropna().corr().iloc[0, 1], k.go_xy.notna().sum()))
say('Forty and g_top by draft year in the primary sample:')
S = W.dropna(subset=['go', 'g_top', 'forty', 'combine_weight']).copy()
say(S.groupby('draft_year')[['go', 'forty', 'g_top', 'combine_weight']].mean().round(3).to_string())

# ---------------- models
def hc3_fit(y, X):
    f = sm.OLS(y, X).fit(cov_type='HC3', use_t=True); return f
def run(S, xcol='go', fe=False, label=''):
    S = S.dropna(subset=[xcol, 'g_top', 'forty', 'combine_weight'])
    B = pd.DataFrame({'forty': z(S.forty), 'combine_weight': z(S.combine_weight)}, index=S.index)
    if fe: B = B.join(pd.get_dummies(S.draft_year, prefix='y', drop_first=True, dtype=float))
    B = sm.add_constant(B)
    X = B.copy(); X.insert(1, 'go', z(S[xcol]))
    y = z(S.g_top)
    f = hc3_fit(y, X); fo = sm.OLS(y, X).fit()
    lo, hi = f.conf_int().loc['go']
    # Freedman-Lane: permute residuals of the reduced model (with FE if fe)
    red = sm.OLS(y, B).fit(); fitted, res = red.fittedvalues.to_numpy(), red.resid.to_numpy()
    tobs = f.tvalues['go']; Xn = X.to_numpy(); cnt = 0; NP = 10_000
    XtXi = np.linalg.inv(Xn.T @ Xn); A_ = XtXi @ Xn.T; h = np.einsum('ij,ji->i', Xn, A_)
    for _ in range(NP):
        yp = fitted + rng.permutation(res); b = A_ @ yp; e = yp - Xn @ b
        V = A_ @ np.diag(e ** 2 / (1 - h) ** 2) @ A_.T
        cnt += abs(b[1] / np.sqrt(V[1, 1])) >= abs(tobs)
    # partial r
    Cm = B.to_numpy(); rx = X.go - Cm @ np.linalg.lstsq(Cm, X.go, rcond=None)[0]; ry = y - Cm @ np.linalg.lstsq(Cm, y, rcond=None)[0]
    o = dict(label=label, n=len(S), beta=f.params['go'], lo=lo, hi=hi, p_hc3=f.pvalues['go'], p_ols=fo.pvalues['go'],
             p_perm=(cnt + 1) / (NP + 1), partial_r=np.corrcoef(rx, ry)[0, 1])
    say('  {label:55s} n={n} beta={beta:+.3f} [{lo:+.3f},{hi:+.3f}] p(HC3)={p_hc3:.4f} p(OLS)={p_ols:.4f} perm p={p_perm:.4f} partial r={partial_r:+.3f}'.format(**o))
    return o
say('\nGo-route primary z(g_top) ~ z(go) + z(forty) + z(weight) [REG g_top], HC3:')
R = [run(S, label='Frozen primary (reproduction)'),
     run(S, fe=True, label='+ draft-year fixed effects'),
     run(S, xcol='go_xy', label='go speed from x/y displacement'),
     run(S, xcol='go_xy', fe=True, label='go speed from x/y displacement + draft-year FE'),
     run(S[S.draft_year != 2025], label='Excluding 2025 class (different grid)')]
# year-standardised go speed
S2 = S.copy(); S2['go_yz'] = S2.groupby('draft_year').go.transform(z)
R.append(run(S2, xcol='go_yz', label='go speed z-scored within draft year'))
pd.DataFrame(R).to_csv(OUT + 'g2_goroute_results.csv', index=False)
log.close()
