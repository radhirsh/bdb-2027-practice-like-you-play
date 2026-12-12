"""Option D stress test: "Route speed is play speed" (WR go-route drill top speed -> in-game speed and value).

Run from project root: .venv\\Scripts\\python.exe analysis\\agents\\debate\\D\\route_speed.py
Outputs (this folder): wr_players.parquet, results.txt (stdout copy)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/agents/debate/D/'
rng = np.random.default_rng(2027)
NB = 2000
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id')
cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
cs = pd.read_csv(D + 'player_career_successes.csv').set_index('nfl_id')
gm = pd.read_csv(D + 'games.csv')

# ---------------------------------------------------------------- Combine: route drills, several speed definitions
ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[(ct.entity_type == 'PLAYER') & ct.drill_type.str.contains('WR')].sort_values(['event_id', 'time'])
DR = ['GO_ROUTE_RIGHT', 'POST_CORNER_ROUTE_RIGHT', 'GAUNTLET_DRILL', 'DAGGER_ROUTE_LEFT', 'COMEBACK_ROUTE_RIGHT']
ct = ct[ct.drill_name.isin(DR)]


def defs(d):
    s = d.s.to_numpy(float); x = d.x.to_numpy(float); y = d.y.to_numpy(float)
    s3 = pd.Series(s).rolling(3, center=True, min_periods=1).mean().to_numpy()
    s5 = pd.Series(s).rolling(5, center=True, min_periods=1).mean().to_numpy()
    s10 = pd.Series(s).rolling(10, min_periods=10).mean().to_numpy()       # best 1.0-s average
    vxy = np.hypot(x[5:] - x[:-5], y[5:] - y[:-5]) / 0.5                    # displacement speed over 0.5 s
    if s3.max() > 12.5 or (s3 > 0.5).sum() < 11:
        return None
    mv = np.flatnonzero(s3 > 0.5); a, b = mv[0], mv[-1]
    dist = np.hypot(np.diff(x[a:b + 1]), np.diff(y[a:b + 1])).sum()
    i = int(np.argmax(s3))
    dpk = np.hypot(np.diff(x[a:i + 1]), np.diff(y[a:i + 1])).sum()          # distance covered when top speed hit
    return dict(raw=s.max(), s3=s3.max(), s5=s5.max(), s10=np.nanmax(s10), vxy=vxy.max() if len(vxy) else np.nan,
                dist=dist, d_at_peak=dpk, t_at_peak=(i - a) / 10)


rows = []
for (ev, pid, dn), d in ct.groupby(['event_id', 'nfl_id', 'drill_name'], sort=False):
    m = defs(d)
    if m:
        rows.append(dict(event_id=ev, nfl_id=int(pid), drill=dn, t0=d.time.iloc[0], **m))
A = pd.DataFrame(rows)
A['att'] = A.sort_values('t0').groupby(['nfl_id', 'drill']).cumcount() + 1
go = A[A.drill == 'GO_ROUTE_RIGHT']
print(f'GO_ROUTE_RIGHT: {len(go)} attempts, {go.nfl_id.nunique()} players; distance run {go.dist.median():.1f} yd '
      f'(IQR {go.dist.quantile(.25):.1f}-{go.dist.quantile(.75):.1f}); top speed reached after {go.d_at_peak.median():.1f} yd '
      f'/{go.t_at_peak.median():.1f} s')
rep = go[go.att <= 2].pivot(index='nfl_id', columns='att', values='s3').dropna()
print(f'  players with 2 go-route reps: {len(rep)}; r = {np.corrcoef(rep[1], rep[2])[0, 1]:.2f}' if len(rep) > 2 else '')
C = A.groupby(['nfl_id', 'drill'])[['raw', 's3', 's5', 's10', 'vxy']].max().unstack('drill')
C.columns = [f'{a}_{b}' for a, b in C.columns]
f40 = pd.read_parquet('data/combine_forty.parquet').groupby('nfl_id').agg(c_top=('top', 'max'), c_t90=('t90', 'min'))
C = C.join(f40, how='left')

# ---------------------------------------------------------------- Game side: top speed on every play and on GO routes
G = pd.read_parquet('analysis/agents/audit/game_player_play.parquet')
reg = gm.loc[gm.season_type == 'REG', 'game_id']
G = G[G.game_id.isin(reg)]
R = pd.read_parquet('data/game_routes_feats.parquet')[['game_id', 'play_id', 'nfl_id', 'route_ran']]
GR = G.merge(R, on=['game_id', 'play_id', 'nfl_id'], how='inner')
gtop = G.groupby(['nfl_id', 'game_id']).top.max().groupby('nfl_id').agg(['mean', 'size'])
Pg = pd.DataFrame({'g_top': gtop['mean'].where(gtop['size'] >= 5), 'n_games': gtop['size']})
go_g = GR[GR.route_ran == 'GO'].groupby('nfl_id').top
Pg['g_go'] = go_g.mean(); Pg['n_go'] = go_g.size(); Pg['g_go90'] = go_g.quantile(.9)
Pg.loc[Pg.n_go < 10, ['g_go', 'g_go90']] = np.nan
Pg['n_routes'] = GR.groupby('nfl_id').size()
Pg['go_share'] = Pg.n_go / Pg.n_routes
# GO-route speed reliability (odd/even GO routes)
gg = GR[GR.route_ran == 'GO'].copy()
gg['h'] = gg.groupby('nfl_id').cumcount() % 2
h = gg.groupby(['nfl_id', 'h']).top.mean().unstack()
h = h[Pg.n_go.reindex(h.index) >= 20].dropna()
r = np.corrcoef(h[0], h[1])[0, 1]
print(f'In-game GO-route top speed reliability (split-half, SB): {2 * r / (1 + r):.2f}  (n={len(h)} players, 20+ GO routes)')

# ---------------------------------------------------------------- outcomes
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'route_ran', 'target', 'pass_length',
                                                    'rec_yards', 'yards_after_catch', 'expected_yards_after_catch',
                                                    'pass_result'])
pp = pp[pp.route_ran.notna() & pp.game_id.isin(reg)]
pp['tgt'] = pp.target.astype(str).str.upper().isin(['TRUE', '1', '1.0'])
pp['deep_tgt'] = pp.tgt & (pp.pass_length >= 20)
pp['yacoe'] = pp.yards_after_catch - pp.expected_yards_after_catch
pp['yds'] = pp.rec_yards.fillna(0)
O = pp.groupby('nfl_id').agg(routes=('tgt', 'size'), tprr=('tgt', 'mean'), deep_tprr=('deep_tgt', 'mean'),
                             yprr=('yds', 'mean'))
O['yacoe'] = pp[pp.yacoe.notna()].groupby('nfl_id').yacoe.mean().where(pp[pp.yacoe.notna()].groupby('nfl_id').size() >= 10)
so = pd.read_parquet('data/routes_soe.parquet')
O['soe_vert'] = so[so.fam == 'vertical'].groupby('nfl_id').soe.mean().where(so[so.fam == 'vertical'].groupby('nfl_id').size() >= 30)
O['soe_all'] = so.groupby('nfl_id').soe.mean().where(so.groupby('nfl_id').size() >= 30)
O.loc[O.routes < 100, ['tprr', 'deep_tprr', 'yprr']] = np.nan

W = pl[pl.nfl_position == 'WR'][['display_name', 'draft_year', 'draft_overall_pick']].join(
    cr[['forty', 'ten_yd_split', 'combine_weight', 'combine_height']]).join(C).join(Pg).join(O).join(
    cs[['career_offensive_snaps']])
W['pick'] = np.log(W.draft_overall_pick.fillna(260))
W['go'] = W.s3_GO_ROUTE_RIGHT
W.to_parquet(OUT + 'wr_players.parquet')
print('WRs with go-route speed:', W.go.notna().sum(), '| + game top:', W[['go', 'g_top']].notna().all(1).sum(),
      '| + GO-route game speed:', W[['go', 'g_go']].notna().all(1).sum())


def partial(d, x, y, ctrl):
    d = d.dropna(subset=[x, y] + ctrl)
    X = sm.add_constant(d[ctrl]) if ctrl else np.ones((len(d), 1))
    rx = sm.OLS(d[x], X).fit().resid.to_numpy(); ry = sm.OLS(d[y], X).fit().resid.to_numpy()
    r = np.corrcoef(rx, ry)[0, 1]
    bs = np.array([np.corrcoef(rx[i], ry[i])[0, 1] for i in (rng.integers(0, len(rx), len(rx)) for _ in range(NB))])
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / NB)
    rs = pd.Series(rx).rank().corr(pd.Series(ry).rank())
    return dict(n=len(d), r=r, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=p, spearman=rs)


def dR2(d, x, y, ctrl, seeds=50):
    d = d.dropna(subset=[x, y] + ctrl); yv = d[y].to_numpy(); out = []
    for sd in range(seeds):
        pb = np.empty(len(yv)); pf = np.empty(len(yv))
        for tr, te in KFold(5, shuffle=True, random_state=sd).split(yv):
            pb[te] = LinearRegression().fit(d[ctrl].iloc[tr], yv[tr]).predict(d[ctrl].iloc[te])
            pf[te] = LinearRegression().fit(d[ctrl + [x]].iloc[tr], yv[tr]).predict(d[ctrl + [x]].iloc[te])
        out.append((((yv - pb) ** 2).sum() - ((yv - pf) ** 2).sum()) / ((yv - yv.mean()) ** 2).sum())
    return np.mean(out), np.percentile(out, 5), np.percentile(out, 95)


def show(tag, d, x, y, ctrl, dr=False):
    o = partial(d, x, y, ctrl)
    s = f'  {tag:58s} n={o["n"]:3d} r={o["r"]:+.2f} [{o["lo"]:+.2f},{o["hi"]:+.2f}] p={o["p"]:.4f} rho={o["spearman"]:+.2f}'
    if dr:
        m, lo, hi = dR2(d, x, y, ctrl); s += f'  CV dR2={m:+.3f} [{lo:+.3f},{hi:+.3f}]'
    print(s); return o


B = ['forty', 'combine_weight']
print('\n=== 1. Transfer: Combine go-route top speed -> in-game speed (WR only; controls forty + weight) ===')
show('go -> g_top (no controls)', W, 'go', 'g_top', [])
show('forty -> g_top (no controls)', W, 'forty', 'g_top', [])
show('c_top (tracked 40 peak) -> g_top', W, 'c_top', 'g_top', [])
show('go -> g_top | forty, weight', W, 'go', 'g_top', B, True)
show('go -> g_top | c_top, forty, weight', W, 'go', 'g_top', ['c_top'] + B, True)
show('go -> g_top | forty, 10yd, weight, height, pick', W, 'go', 'g_top', B + ['ten_yd_split', 'combine_height', 'pick'], True)
show('go -> GO-route game speed (mean) | forty, weight', W, 'go', 'g_go', B, True)
show('go -> GO-route game speed (p90) | forty, weight', W, 'go', 'g_go90', B, True)
show('forty -> GO-route game speed | weight', W, 'forty', 'g_go', ['combine_weight'], True)
print('\n=== 2. Robustness ===')
for dfn in ['raw', 's3', 's5', 's10', 'vxy']:
    show(f'definition {dfn:4s}: go -> g_top | forty, weight', W, f'{dfn}_GO_ROUTE_RIGHT', 'g_top', B)
d = W.dropna(subset=['go', 'g_top'] + B).copy()
X = sm.add_constant(d[B + ['go']]); m = sm.OLS(d.g_top, X).fit()
inf = m.get_influence(); st = inf.resid_studentized_external; ck = inf.cooks_distance[0]
print(f'  OLS b(go)={m.params.go:+.3f} yd/s per yd/s (p={m.pvalues.go:.4f}); max |stud resid| {np.abs(st).max():.1f}; '
      f'max Cook {ck.max():.2f}')
keep = (np.abs(st) < 2.5) & (ck < 4 / len(d))
show(f'drop {(~keep).sum()} influential (|t|>2.5 or Cook>4/n)', d[keep], 'go', 'g_top', B)
mh = sm.RLM(d.g_top, X, M=sm.robust.norms.HuberT()).fit()
print(f'  Huber robust b(go)={mh.params.go:+.3f} p={mh.pvalues.go:.4f}')
for yr in sorted(d.draft_year.unique()):
    show(f'class {yr}', d[d.draft_year == yr], 'go', 'g_top', B)
    show(f'leave out class {yr}', d[d.draft_year != yr], 'go', 'g_top', B)
show('go -> g_top | forty, weight, n_games', W, 'go', 'g_top', B + ['n_games'])
print('\n=== 3. Opportunity confound ===')
show('go -> GO-route share of routes | forty, weight', W, 'go', 'go_share', B)
show('go -> g_top | forty, weight, go_share', W, 'go', 'g_top', B + ['go_share'])
show('go -> GO-route game speed | forty, weight, go_share', W, 'go', 'g_go', B + ['go_share'])
print('\n=== 4. Reliability / what the go route measures ===')
for c in ['s3_POST_CORNER_ROUTE_RIGHT', 's3_GAUNTLET_DRILL', 's3_DAGGER_ROUTE_LEFT', 's3_COMEBACK_ROUTE_RIGHT', 'c_top', 'forty']:
    show(f'go vs {c}', W, 'go', c, [])
show('go vs gauntlet | forty, weight', W, 'go', 's3_GAUNTLET_DRILL', B)
show('go vs post-corner | forty, weight', W, 'go', 's3_POST_CORNER_ROUTE_RIGHT', B)
show('gauntlet -> g_top | forty, weight', W, 's3_GAUNTLET_DRILL', 'g_top', B, True)
show('post-corner -> g_top | forty, weight', W, 's3_POST_CORNER_ROUTE_RIGHT', 'g_top', B, True)
# composite: mean of z(go), z(post-corner), z(gauntlet)
zz = lambda v: (v - v.mean()) / v.std()
W['route_speed'] = pd.concat([zz(W.go), zz(W.s3_POST_CORNER_ROUTE_RIGHT), zz(W.s3_GAUNTLET_DRILL)], axis=1).mean(1, skipna=True)
W['route_speed_n'] = W[['go', 's3_POST_CORNER_ROUTE_RIGHT', 's3_GAUNTLET_DRILL']].notna().sum(1)
show('composite route speed (go+post-corner+gauntlet) -> g_top | forty, weight', W[W.route_speed_n >= 2], 'route_speed', 'g_top', B, True)
show('game-side: g_top vs g_go (no controls)', W, 'g_top', 'g_go', [])

print('\n=== 5. Play Speed over Expected (PSOE = game top speed - forty/weight prediction) and does it matter ===')
d = W.dropna(subset=['g_top'] + B).copy()
d['psoe'] = sm.OLS(d.g_top, sm.add_constant(d[B])).fit().resid
W['psoe'] = d.psoe
show('go -> PSOE', W, 'go', 'psoe', [])
for y in ['soe_vert', 'soe_all', 'deep_tprr', 'tprr', 'yprr', 'yacoe', 'career_offensive_snaps']:
    show(f'PSOE -> {y} | forty, weight, pick', W, 'psoe', y, B + ['pick'])
for y in ['soe_vert', 'deep_tprr', 'tprr', 'yprr', 'yacoe', 'career_offensive_snaps']:
    show(f'go (Combine) -> {y} | forty, weight, pick', W, 'go', y, B + ['pick'])
    show(f'forty (Combine) -> {y} | weight, pick', W, 'forty', y, ['combine_weight', 'pick'])
W.to_parquet(OUT + 'wr_players.parquet')
lb = W.dropna(subset=['go', 'psoe']).sort_values('psoe', ascending=False)[
    ['display_name', 'draft_year', 'forty', 'go', 'c_top', 'g_top', 'psoe', 'n_games']]
print('\nTop/bottom PSOE with go-route speed:'); print(lb.head(8).round(2).to_string()); print(lb.tail(5).round(2).to_string())
