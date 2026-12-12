"""Game DB measures: context adjustment, split-half reliability, Combine->game transfer (controls CB/S + weight), Holm."""
import os, numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
rng = np.random.default_rng(3)
D = 'data/nfl-big-data-bowl-2027/'
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id'); cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'coverage_assignment', 'team_coverage_man_zone', 'pass_result'], low_memory=False)
G = pd.read_parquet('analysis/agents/db/game_db_plays.parquet').merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')
G['cov'] = G.coverage_assignment.fillna('NA'); G['mz'] = G.team_coverage_man_zone.fillna('NA')
RE = ['r_gain05', 'r_gain10', 'r_accpk', 'r_t_accpk', 'r_v10']
BP = ['b_speed', 'b_plant_acc', 'b_dip', 'b_reacc', 'b_v05', 'b_v10', 'b_gain10', 'b_t_trans', 'b_turn']
adj = {}
for f in RE:
    d = G.dropna(subset=[f, 'r_s0'])
    m = smf.ols(f'{f} ~ C(cov) + C(mz) + bs(r_s0, df=4)', d).fit(); adj[f] = (d.index, m.resid)
for f in BP:
    d = G.dropna(subset=[f])
    m = smf.ols(f'{f} ~ C(cov) + C(mz) + b_before_pf', d).fit(); adj[f] = (d.index, m.resid)
for f, (ix, r) in adj.items():
    G.loc[ix, f + '_adj'] = r
CL = None
if os.path.exists('analysis/agents/db/game_closing.parquet'):
    CC = pd.read_parquet('analysis/agents/db/game_closing.parquet').merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')
    CC = CC[CC.d0 <= 15].copy(); CC['cov'] = CC.coverage_assignment.fillna('NA')
    for f in ['close05', 'close10']:
        CC[f + '_adj'] = smf.ols(f'{f} ~ bs(d0, df=4) + C(cov)', CC).fit().resid
    CL = CC
def split_half(df, col, min_n, reps=20):
    out = []
    grp = [d[col].dropna().to_numpy() for _, d in df.groupby('nfl_id')]
    grp = [v for v in grp if len(v) >= min_n]
    for _ in range(reps):
        a, b = [], []
        for v in grp:
            i = rng.permutation(len(v)); h = len(v) // 2; a.append(v[i[:h]].mean()); b.append(v[i[h:]].mean())
        out.append(np.corrcoef(a, b)[0, 1])
    r = np.mean(out); return 2 * r / (1 + r), len(grp)
rows = []
for f in RE: rows.append((f, *split_half(G, f + '_adj', 50)))
for f in BP: rows.append((f, *split_half(G, f + '_adj', 30)))
if CL is not None:
    for f in ['close05', 'close10']: rows.append((f, *split_half(CL, f + '_adj', 15)))
R = pd.DataFrame(rows, columns=['game_measure', 'SB_reliability', 'n_players']); print(R.round(3).to_string(index=False))
R.to_csv('analysis/agents/db/game_reliability.csv', index=False)

# per-player game means (adjusted)
cnt = G.groupby('nfl_id').agg(n_re=('r_gain10', 'count'), n_bp=('b_speed', 'count'))
GP = G.groupby('nfl_id')[[f + '_adj' for f in RE + BP]].mean().join(cnt)
if CL is not None:
    GP = GP.join(CL.groupby('nfl_id')[['close05_adj', 'close10_adj']].mean()).join(CL.groupby('nfl_id').size().rename('n_cl'))
# Combine composite: mean of within-drill z (45 & 90 drills)
P = pd.read_parquet('analysis/agents/db/combine_bp_players.parquet')
for f in ['bp_speed', 'plant_acc', 'dip', 'reacc', 'v05', 'v10', 'gain10', 't_trans', 'turn']:
    P['c_' + f] = P[['c45_' + f, 'c90_' + f]].mean(axis=1)
X = P.join(GP, how='inner').join(pl[['nfl_position']]).join(cr[['combine_weight', 'forty', 'ten_yd_split', 'three_cone', 'short_shuttle']])
X['safety'] = X.nfl_position.isin(['SS', 'FS', 'DB']).astype(float)
X = X[X.nfl_position.isin(['CB', 'SS', 'FS', 'DB'])]
print('DBs with combine + game:', len(X))
PAIRS = [('c_bp_speed', 'b_speed_adj'), ('c_t_trans', 'b_t_trans_adj'), ('c_plant_acc', 'b_plant_acc_adj'), ('c_dip', 'b_dip_adj'),
         ('c_reacc', 'b_reacc_adj'), ('c_v05', 'b_v05_adj'), ('c_v10', 'b_v10_adj'), ('c_gain10', 'b_gain10_adj'),
         ('c_reacc', 'r_accpk_adj'), ('c_gain10', 'r_gain10_adj'), ('c_v05', 'r_gain05_adj'), ('c_t_trans', 'r_t_accpk_adj')]
if CL is not None: PAIRS += [('c_gain10', 'close10_adj'), ('c_reacc', 'close10_adj')]
PAIRS += [('forty', 'r_gain10_adj'), ('forty', 'b_speed_adj'), ('three_cone', 'b_t_trans_adj')]
def z(v): return (v - v.mean()) / v.std()
rows = []
for c, g in PAIRS:
    nmin = 'n_cl' if 'close' in g else ('n_re' if g.startswith('r_') else 'n_bp')
    d = X[X[nmin] >= (15 if 'close' in g else 30)][[c, g, 'safety', 'combine_weight']].dropna()
    fit = sm.OLS(z(d[g]), sm.add_constant(pd.DataFrame({'cz': z(d[c]), 'safety': d.safety, 'wt': z(d.combine_weight)}))).fit(cov_type='HC3')
    ci = fit.conf_int().loc['cz']
    rows.append(dict(combine=c, game=g, n=len(d), beta_sd=fit.params['cz'], lo=ci[0], hi=ci[1], p=fit.pvalues['cz']))
T = pd.DataFrame(rows); T['p_holm'] = multipletests(T.p, method='holm')[1]
print(T.round(3).to_string(index=False)); T.to_csv('analysis/agents/db/transfer.csv', index=False)
X.to_parquet('analysis/agents/db/db_players.parquet')
