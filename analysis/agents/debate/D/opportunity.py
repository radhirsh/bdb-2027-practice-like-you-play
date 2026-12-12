"""Option D check 2: is the go-route -> game top speed link an opportunity artefact?

g_top (audit) = mean over games of the per-game max speed over ALL snapped plays (incl. punts, returns, YAC).
Here: where is the per-game max reached, and does the link survive per-opportunity speed definitions?
Run from project root after route_speed.py.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/agents/debate/D/'
rng = np.random.default_rng(7)
W = pd.read_parquet(OUT + 'wr_players.parquet')
gm = pd.read_csv(D + 'games.csv')
G = pd.read_parquet('analysis/agents/audit/game_player_play.parquet')
G = G[G.game_id.isin(gm.loc[gm.season_type == 'REG', 'game_id']) & G.nfl_id.isin(W.index)]
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'route_ran', 'target', 'rec_yards',
                                                    'yards_after_catch', 'play_description', 'pass_result'])
pp = pp[pp.nfl_id.isin(W.index)]
G = G.merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')
desc = G.play_description.fillna('').str.lower()
G['kind'] = np.select([desc.str.contains('punt'), G.route_ran.notna() & (G.rec_yards.fillna(0) > 0),
                       G.route_ran.notna(), G.play_description.isna()],
                      ['punt/ST', 'route+catch', 'route, no catch', 'no player_play row'], 'other offense')
i = G.groupby(['nfl_id', 'game_id']).top.idxmax()
print('Where each WR-game max speed happens (share of player-games):')
print(G.loc[i, 'kind'].value_counts(normalize=True).round(3).to_string())

rt = G[G.route_ran.notna()]
nc = rt[rt.rec_yards.fillna(0) <= 0]      # routes without a catch by this player: pure route-running speed
per = pd.DataFrame({
    'g_route_max': rt.groupby(['nfl_id', 'game_id']).top.max().groupby('nfl_id').mean(),
    'g_nocatch_p90': nc.groupby('nfl_id').top.quantile(.9),
    'g_nocatch_p95': nc.groupby('nfl_id').top.quantile(.95),
    'g_route_p90': rt.groupby('nfl_id').top.quantile(.9),
    'routes_pg': rt.groupby(['nfl_id', 'game_id']).size().groupby('nfl_id').mean(),
    'n_nc': nc.groupby('nfl_id').size(),
    'plays_pg': G.groupby(['nfl_id', 'game_id']).size().groupby('nfl_id').mean()})
per.loc[per.n_nc < 100, ['g_nocatch_p90', 'g_nocatch_p95']] = np.nan
W = W.drop(columns=[c for c in per.columns if c in W.columns]).join(per)
# split-half reliability of the no-catch p90
nc = nc.assign(h=nc.groupby('nfl_id').cumcount() % 2)
h = nc.groupby(['nfl_id', 'h']).top.quantile(.9).unstack()
h = h[per.n_nc.reindex(h.index) >= 100].dropna(); r = np.corrcoef(h[0], h[1])[0, 1]
print(f'\nno-catch route p90 speed reliability (split-half SB) {2 * r / (1 + r):.2f} n={len(h)}')


def partial(d, x, y, ctrl):
    d = d.dropna(subset=[x, y] + ctrl)
    X = sm.add_constant(d[ctrl])
    rx = sm.OLS(d[x], X).fit().resid.to_numpy(); ry = sm.OLS(d[y], X).fit().resid.to_numpy()
    r = np.corrcoef(rx, ry)[0, 1]
    bs = np.array([np.corrcoef(rx[j], ry[j])[0, 1] for j in (rng.integers(0, len(rx), len(rx)) for _ in range(2000))])
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / 2000)
    print(f'  {x:6s} -> {y:15s} | {",".join(ctrl):45s} n={len(d):3d} r={r:+.2f} [{np.percentile(bs, 2.5):+.2f},'
          f'{np.percentile(bs, 97.5):+.2f}] p={p:.4f}')


B = ['forty', 'combine_weight']
print('\nTransfer under opportunity-neutral game speed definitions:')
for y in ['g_top', 'g_route_max', 'g_route_p90', 'g_nocatch_p90', 'g_nocatch_p95', 'g_go90']:
    partial(W, 'go', y, B)
    partial(W, 'go', y, B + ['plays_pg'])
partial(W, 'forty', 'g_nocatch_p90', ['combine_weight'])
partial(W, 'go', 'plays_pg', B)
partial(W, 'go', 'career_offensive_snaps', B + ['pick'])
W.to_parquet(OUT + 'wr_players.parquet')
