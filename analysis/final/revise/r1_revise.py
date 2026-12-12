"""Revision analyses (judge fixes 1, 5, 7, 8, 9). Regular-season games only. Run from the project root:
    .venv\\Scripts\\python.exe analysis\\final\\revise\\r1_revise.py

Inputs (frozen, nothing upstream is modified):
  analysis/final/goroute/wr_goroute.parquet           WR table (go, forty, weight, g_top, ...)
  analysis/final/goroute/cache/wr_game_player_play.parquet   per WR player-play top speed (all game types; REG filtered here)
  data/.../games.csv, player_play.csv                 season type; alignment, route, pass length, target
Outputs (analysis/final/revise/): r1_revise.txt, r1_role.csv, r1_pairs.csv, r1_case_pair.json, r1_outliers.csv
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

D = 'data/nfl-big-data-bowl-2027/'
GO = 'analysis/final/goroute/'
OUT = 'analysis/final/revise/'
BASE = ['forty', 'combine_weight']
log = open(OUT + 'r1_revise.txt', 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s); log.write(s + '\n')


def z(v):
    return (v - v.mean()) / v.std(ddof=1)


def fl_fit(S, x, y, ctrl, nperm=10_000, seed=2027):
    """Standardised OLS, HC3 CI/p for x, Freedman-Lane permutation of the HC3 t (same procedure as the gate)."""
    S = S.dropna(subset=[x, y] + ctrl)
    B = sm.add_constant(pd.DataFrame({c: z(S[c]) for c in ctrl}, index=S.index))
    X = B.copy(); X.insert(1, x, z(S[x])); yv = z(S[y])
    f = sm.OLS(yv, X).fit(cov_type='HC3', use_t=True)
    lo, hi = f.conf_int().loc[x]
    red = sm.OLS(yv, B).fit(); fit, res = red.fittedvalues.to_numpy(), red.resid.to_numpy()
    Xn = X.to_numpy(); A = np.linalg.inv(Xn.T @ Xn) @ Xn.T; h = np.einsum('ij,ji->i', Xn, A)
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(nperm):
        yp = fit + rng.permutation(res); b = A @ yp; e = yp - Xn @ b
        se = np.sqrt(((A[1] ** 2) * e ** 2 / (1 - h) ** 2).sum())
        cnt += abs(b[1] / se) >= abs(f.tvalues[x])
    return dict(n=len(S), beta=f.params[x], lo=lo, hi=hi, p=f.pvalues[x], p_perm=(cnt + 1) / (nperm + 1))


def fmt(o):
    return (f"n {o['n']}  beta {o['beta']:+.3f} [{o['lo']:+.3f}, {o['hi']:+.3f}]  p(HC3) {o['p']:.4f}  "
            f"perm p {o['p_perm']:.4f}")


W = pd.read_parquet(GO + 'wr_goroute.parquet').sort_index()   # same row order as the notebook
gm = pd.read_csv(D + 'games.csv')
REG = set(gm.loc[gm.season_type == 'REG', 'game_id'])
C = pd.read_parquet(GO + 'cache/wr_game_player_play.parquet')
C = C[C.game_id.isin(REG)]
# ---- 0. rebuild g_top on REG from the cache and check it equals the frozen value
pg = C.groupby(['nfl_id', 'game_id']).top.max().rename('gmax').reset_index()
st = pg.groupby('nfl_id').gmax.agg(['mean', 'size'])
chk = W[['g_top']].join(st['mean'].where(st['size'] >= 5).rename('g_rb')).dropna()
say(f'0. g_top rebuilt from cache on REG: max |diff| vs frozen = {np.abs(chk.g_top - chk.g_rb).max():.2e} (n {len(chk)})')
assert np.abs(chk.g_top - chk.g_rb).max() < 1e-9

S = W.dropna(subset=['go', 'g_top'] + BASE).copy()
assert len(S) == 63

# ---- 1. football units
raw = sm.OLS(S.g_top, sm.add_constant(S[['go'] + BASE])).fit().params['go']
sd_go = S.go.std(ddof=1); sd_g = S.g_top.std(ddof=1)
say('\n1. FOOTBALL UNITS (n 63 WRs)')
say(f'  SD of Go-Route Speed {sd_go:.2f} yd/s ({sd_go * 2.04545:.2f} mph); SD of game top speed {sd_g:.2f} yd/s')
say(f'  raw slope {raw:.3f} yd/s game per yd/s go; 1 SD of go route (forty and weight held fixed) -> '
    f'{raw * sd_go:+.2f} yd/s = {raw * sd_go * 2.04545:+.2f} mph of mean per-game max speed')
# ---- 2. tiebreaker base rate on equal-forty pairs
ids = S.index.to_numpy(); fo = S.forty.to_numpy(); go = S.go.to_numpy(); gt = S.g_top.to_numpy()
ii, jj = np.triu_indices(len(S), 1)
eq = np.abs(fo[ii] - fo[jj]) <= 0.02 + 1e-9
pi, pj = ii[eq], jj[eq]
dgo = go[pi] - go[pj]; dgt = gt[pi] - gt[pj]


def conc(dg, dt, thr):
    k = np.abs(dg) >= thr
    return k.sum(), np.mean(np.sign(dg[k]) == np.sign(dt[k])) if k.any() else np.nan


rng = np.random.default_rng(2027)
say('\n2. EQUAL-FORTY PAIRS (|forty difference| <= 0.02 s), all 63 WRs')
say(f'  pairs: {eq.sum()}')
PR = []
for thr in (0.0, 0.5, 1.0):
    n_, c_ = conc(dgo, dgt, thr)
    # permutation null: shuffle go across players (forties and game speeds fixed)
    null = []
    for _ in range(5000):
        g2 = rng.permutation(go); null.append(conc(g2[pi] - g2[pj], dgt, thr)[1])
    null = np.array(null)
    p = (1 + np.sum(null >= c_)) / (1 + len(null))
    share = n_ / eq.sum()
    say(f'  go gap >= {thr:.1f} yd/s: {n_} pairs ({100 * share:.0f}% of equal-forty pairs); faster go-route runner has the '
        f'higher game top speed in {100 * c_:.0f}% (permutation null mean {100 * np.nanmean(null):.0f}%, one-sided p {p:.4f})')
    PR.append(dict(threshold=thr, n_pairs=n_, share_of_pairs=share, concordance=c_, null_mean=np.nanmean(null), p_one_sided=p))
pd.DataFrame(PR).to_csv(OUT + 'r1_pairs.csv', index=False)

# ---- 3. case pair, outcome-blind rule
say('\n3. CASE PAIR (outcome-blind rule)')
RULE = ('Among the 63 model WRs: forties within 0.02 s, weights within 10 lb, same draft class, each with >= 15 '
        'regular-season games; take the pair with the largest Go-Route Speed gap.')
say('  rule: ' + RULE)
best = None
for a, b in zip(pi, pj):
    A_, B_ = S.iloc[a], S.iloc[b]
    if abs(A_.combine_weight - B_.combine_weight) <= 10 and A_.draft_year == B_.draft_year and min(A_.n_games, B_.n_games) >= 15:
        g = abs(A_.go - B_.go)
        if best is None or g > best[0]:
            best = (g, ids[a], ids[b])
_, a, b = best
fast, slow = (a, b) if W.go[a] > W.go[b] else (b, a)
m_full = sm.OLS(S.g_top, sm.add_constant(S[['go'] + BASE])).fit()
m_base = sm.OLS(S.g_top, sm.add_constant(S[BASE])).fit()
case = dict(rule=RULE, players=[])
for pid in (fast, slow):
    r = W.loc[pid]
    x1 = sm.add_constant(W.loc[[pid], ['go'] + BASE], has_constant='add')
    x0 = sm.add_constant(W.loc[[pid], BASE], has_constant='add')
    games = pg[pg.nfl_id == pid].merge(gm[['game_id', 'season', 'week']], on='game_id').sort_values(['season', 'week'])
    case['players'].append(dict(nfl_id=int(pid), name=r.display_name, draft_year=int(r.draft_year), forty=float(r.forty),
                                weight=float(r.combine_weight), go=float(r.go), g_top=float(r.g_top), n_games=int(r.n_games),
                                expected_forty_weight=float(m_base.predict(x0).iloc[0]),
                                expected_with_go=float(m_full.predict(x1).iloc[0]), go_event_id=r.go_event_id,
                                per_game_max=[dict(game_id=int(g.game_id), season=int(g.season), week=int(g.week),
                                                   gmax=round(float(g.gmax), 3)) for g in games.itertuples()]))
F_, L_ = case['players']
case['go_gap'] = F_['go'] - L_['go']
case['g_top_gap'] = F_['g_top'] - L_['g_top']
case['g_top_gap_predicted'] = raw * case['go_gap'] + (m_full.params['forty'] * (F_['forty'] - L_['forty']) +
                                                      m_full.params['combine_weight'] * (F_['weight'] - L_['weight']))
for p in case['players']:
    say(f"  {p['name']} ({p['draft_year']}): forty {p['forty']:.2f}, weight {p['weight']:.0f}, go {p['go']:.2f}, "
        f"g_top {p['g_top']:.2f} over {p['n_games']} games; forty+weight expects {p['expected_forty_weight']:.2f}, "
        f"model with go expects {p['expected_with_go']:.2f}")
say(f"  go gap {case['go_gap']:.2f} yd/s -> model-predicted g_top gap {case['g_top_gap_predicted']:+.2f}; "
    f"observed {case['g_top_gap']:+.2f} yd/s")
# the old (Palmer vs Mitchell) pair, for the record
pal, mit = 56056, 57173
gap_old = W.g_top[pal] - W.g_top[mit]; pred_old = raw * (W.go[pal] - W.go[mit]) + m_full.params['forty'] * (
    W.forty[pal] - W.forty[mit]) + m_full.params['combine_weight'] * (W.combine_weight[pal] - W.combine_weight[mit])
say(f'  previous pair Palmer vs Mitchell: g_top gap {gap_old:+.2f} vs model-predicted {pred_old:+.2f} yd/s '
    f'(raw-slope-only prediction {raw * (W.go[pal] - W.go[mit]):+.2f})')
json.dump(case, open(OUT + 'r1_case_pair.json', 'w'), indent=1)

# ---- 4. role / alignment controls
say('\n4. ROLE CONTROLS (REG routes in player_play)')
pp = pd.read_csv(D + 'player_play.csv', low_memory=False,
                 usecols=['game_id', 'play_id', 'nfl_id', 'lined_up_position', 'route_ran', 'pass_length', 'target'])
pp = pp[pp.game_id.isin(REG) & pp.nfl_id.isin(W.index)]
Cr = C.merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')   # tracked plays (as in the notebook's G)
RT = Cr[Cr.route_ran.notna()]
R = RT[RT.nfl_id.isin(S.index)].groupby('nfl_id').agg(n_routes=('route_ran', 'size'),
                             slot_share=('lined_up_position', lambda v: np.mean(v == 'SLOT_WR')),
                             deep_share=('route_ran', lambda v: np.mean(np.isin(v, ['GO', 'POST', 'CORNER']))),
                             go_share=('route_ran', lambda v: np.mean(v == 'GO')))
tg = RT[(RT.target == 1) & RT.nfl_id.isin(S.index)].groupby('nfl_id').pass_length.agg(['mean', 'size']).rename(columns={'mean': 'adot', 'size': 'n_tgt'})
R = R.join(tg)
R.loc[R.n_tgt < 10, 'adot'] = np.nan
S2 = S.join(R)
say(f"  slot share median {S2.slot_share.median():.2f} (IQR {S2.slot_share.quantile(.25):.2f}-{S2.slot_share.quantile(.75):.2f}); "
    f"deep (GO/POST/CORNER) share median {S2.deep_share.median():.2f}; aDOT median {S2.adot.median():.1f} yd")
say(f"  corr(go, slot share) {S2[['go', 'slot_share']].corr().iloc[0, 1]:+.2f}; corr(go, deep share) "
    f"{S2[['go', 'deep_share']].corr().iloc[0, 1]:+.2f}; corr(go, aDOT) {S2[['go', 'adot']].corr().iloc[0, 1]:+.2f}")
RR = []
for lab, ctrl, d in (('Frozen primary (reproduction)', BASE, S2),
                     ('+ slot share', BASE + ['slot_share'], S2),
                     ('+ deep-route share (GO/POST/CORNER)', BASE + ['deep_share'], S2),
                     ('+ aDOT (>= 10 targets)', BASE + ['adot'], S2),
                     ('+ slot share + deep share + aDOT', BASE + ['slot_share', 'deep_share', 'adot'], S2)):
    o = fl_fit(d, 'go', 'g_top', ctrl); RR.append(dict(label=lab, **o)); say(f'  {lab:40s} {fmt(o)}')
# within-role outcome: per-game max on outside-aligned routes only (games with >= 5 outside routes; >= 5 such games)
for pos, lab in (('WR', 'outside'), ('SLOT_WR', 'slot')):
    q = Cr[Cr.lined_up_position == pos].groupby(['nfl_id', 'game_id']).top.agg(['max', 'size'])
    q = q[q['size'] >= 5].groupby('nfl_id')['max'].agg(['mean', 'size'])
    S2[f'g_top_{lab}'] = q['mean'].where(q['size'] >= 5)
    o = fl_fit(S2, 'go', f'g_top_{lab}', BASE); RR.append(dict(label=f'Outcome: {lab} routes only', **o))
    say(f'  {"Outcome: per-game max on " + lab + " routes only":40s} {fmt(o)}')
pd.DataFrame(RR).to_csv(OUT + 'r1_role.csv', index=False)

# ---- 5. added-variable outliers
say('\n5. ADDED-VARIABLE RESIDUALS (forty + weight partialled)')
Xc = sm.add_constant(S[BASE])
S['rx'] = S.go - sm.OLS(S.go, Xc).fit().fittedvalues
S['ry'] = S.g_top - sm.OLS(S.g_top, Xc).fit().fittedvalues
S = S.join(R[['n_routes']])
S['routes_pg'] = S.n_routes / S.n_games
med_g, med_r = S.n_games.median(), S.routes_pg.median()
say(f'  all 63: median games {med_g:.0f}, median routes per game {med_r:.1f}')
O = S[S.ry < -0.8].sort_values('ry')[['display_name', 'draft_year', 'draft_overall_pick', 'n_games', 'routes_pg', 'g_top', 'rx', 'ry']]
say(O.round(2).to_string())
O.to_csv(OUT + 'r1_outliers.csv')
o = fl_fit(S[S.ry >= -0.8], 'go', 'g_top', BASE)
say(f'  primary without these {len(O)} WRs: {fmt(o)}')
log.close()
