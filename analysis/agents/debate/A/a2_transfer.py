"""A2: in-game Drive Over Expected (DOE) = speed 0.5 s after the plant, residual on coverage, man/zone, before-throw,
backpedal speed, turn angle, season; reliability; Combine -> game transfer with controls, robustness, disattenuation."""
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
rng = np.random.default_rng(7)
D = 'data/nfl-big-data-bowl-2027/'
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id'); cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'coverage_assignment', 'team_coverage_man_zone'], low_memory=False)
G = pd.read_parquet('analysis/agents/db/game_db_plays.parquet').merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')
G['cov'] = G.coverage_assignment.fillna('NA'); G['mz'] = G.team_coverage_man_zone.fillna('NA')
G = G.dropna(subset=['b_v05', 'b_speed', 'b_turn']).copy()
for f in ['b_v05', 'b_v10']:
    m = smf.ols(f'{f} ~ C(cov) + C(mz) + b_before_pf + bs(b_speed, df=4) + bs(b_turn, df=4) + bs(b_len, df=3) + C(season)', G).fit()
    G[f + '_doe'] = m.resid; print(f, 'context R2', round(m.rsquared, 3))
G['doe'] = G[['b_v05_doe', 'b_v10_doe']].mean(axis=1)
G.to_parquet('analysis/agents/debate/A/a2_game_doe_plays.parquet')
def split_half(col, min_n=30, reps=50):
    grp = [d[col].to_numpy() for _, d in G.groupby('nfl_id') if len(d) >= min_n]; out = []
    for _ in range(reps):
        a, b = [], []
        for v in grp:
            i = rng.permutation(len(v)); h = len(v) // 2; a.append(v[i[:h]].mean()); b.append(v[i[h:]].mean())
        out.append(np.corrcoef(a, b)[0, 1])
    r = np.mean(out); return 2 * r / (1 + r), len(grp)
rel = {c: split_half(c) for c in ['b_v05_doe', 'b_v10_doe', 'doe']}
# season-to-season stability
S = G.groupby(['nfl_id', 'season']).agg(m=('doe', 'mean'), n=('doe', 'size')).reset_index(); S = S[S.n >= 30]
S2 = S.pivot(index='nfl_id', columns='season', values='m')
yy = [(a, a + 1) for a in (2023, 2024) if a in S2 and a + 1 in S2]
yoy = [(S2[[a, b]].dropna().shape[0], S2[[a, b]].dropna().corr().iloc[0, 1]) for a, b in yy]
print('reliability', {k: (round(v[0], 3), v[1]) for k, v in rel.items()}, 'year-to-year', [(n, round(r, 3)) for n, r in yoy])
GP = G.groupby('nfl_id').agg(doe=('doe', 'mean'), doe05=('b_v05_doe', 'mean'), doe10=('b_v10_doe', 'mean'), n_bp=('doe', 'size'))
P0 = pd.read_parquet('analysis/agents/db/combine_bp_players.parquet')
P0['c_v05'] = P0[['c45_v05', 'c90_v05']].mean(axis=1); P0['c_v10'] = P0[['c45_v10', 'c90_v10']].mean(axis=1)
P0['c_drive'] = P0[['c_v05', 'c_v10']].mean(axis=1); P0['c45_drive'] = P0[['c45_v05', 'c45_v10']].mean(axis=1)
P1 = pd.read_parquet('analysis/agents/debate/A/a1_combine_players.parquet')
X = P0[['c_v05', 'c_v10', 'c_drive', 'c45_v05', 'c90_v05', 'c45_drive']].join(P1[['sg_v05_z', 'sg_drive_z', 'sg_v05_oe']]).join(GP, how='inner')
X = X.join(pl[['nfl_position', 'draft_year', 'draft_overall_pick']]).join(cr[['combine_weight', 'forty', 'ten_yd_split']])
X = X[X.nfl_position.isin(['CB', 'SS', 'FS', 'DB']) & (X.n_bp >= 30)].copy()
X['safety'] = (X.nfl_position != 'CB').astype(float); X['lpick'] = np.log(X.draft_overall_pick.fillna(260))
X.to_parquet('analysis/agents/debate/A/a2_players.parquet')
def z(v): return (v - v.mean()) / v.std()
def fit(c, g, d, ctrl=('safety', 'combine_weight'), perm=0):
    d = d[[c, g, *ctrl]].dropna()
    Z = pd.DataFrame({'cz': z(d[c])}); [Z.__setitem__(k, d[k] if k == 'safety' else z(d[k])) for k in ctrl]
    if 'safety' in ctrl and d.safety.nunique() < 2: Z = Z.drop(columns='safety')
    f = sm.OLS(z(d[g]), sm.add_constant(Z)).fit(cov_type='HC3'); ci = f.conf_int().loc['cz']
    out = dict(combine=c, game=g, ctrl='+'.join(ctrl), n=len(d), beta=f.params.cz, lo=ci[0], hi=ci[1], p=f.pvalues.cz)
    if perm:
        y = z(d[g]).to_numpy(); base = Z.drop(columns='cz'); bs_ = []
        for _ in range(perm):
            Zp = Z.copy(); Zp['cz'] = rng.permutation(Z.cz.to_numpy()); bs_.append(sm.OLS(y, sm.add_constant(Zp)).fit().params['cz'])
        out['p_perm'] = (np.sum(np.abs(bs_) >= abs(f.params.cz)) + 1) / (perm + 1)
    return out
rows = []
for c in ['c_v05', 'c_v10', 'c_drive', 'c45_v05', 'c90_v05', 'sg_v05_z', 'sg_drive_z', 'sg_v05_oe']:
    for g in ['doe05', 'doe']:
        rows.append(fit(c, g, X))
for ctrl in [('safety', 'combine_weight', 'forty'), ('safety', 'combine_weight', 'forty', 'lpick'), ('safety', 'combine_weight', 'forty', 'lpick', 'ten_yd_split')]:
    rows.append(fit('c_v05', 'doe05', X, ctrl))
rows.append(fit('c_v05', 'doe05', X, perm=5000)); rows[-1]['ctrl'] += ' [perm]'
for pos, d in [('CB', X[X.safety == 0]), ('S', X[X.safety == 1])]:
    r = fit('c_v05', 'doe05', d); r['ctrl'] += f' [{pos} only]'; rows.append(r)
for yr in (2023, 2024, 2025):
    r = fit('c_v05', 'doe05', X[X.draft_year == yr]); r['ctrl'] += f' [class {yr}]'; rows.append(r)
# leave-one-class-out robustness
for yr in (2023, 2024, 2025):
    r = fit('c_v05', 'doe05', X[X.draft_year != yr]); r['ctrl'] += f' [drop {yr}]'; rows.append(r)
# min-play threshold
for k in (60, 100):
    r = fit('c_v05', 'doe05', X[X.n_bp >= k]); r['ctrl'] += f' [n_bp>={k}]'; rows.append(r)
# Spearman
from scipy import stats
rs = stats.spearmanr(X.c_v05, X.doe05, nan_policy='omit'); print('Spearman c_v05 vs doe05', round(rs[0], 3), round(rs[1], 4))
T = pd.DataFrame(rows); print(T.round(3).to_string(index=False)); T.to_csv('analysis/agents/debate/A/a2_transfer.csv', index=False)
# disattenuation with bootstrap over players: combine rel (trial composite) & game rel
b = []
d = X[['c_v05', 'doe05', 'safety', 'combine_weight']].dropna()
for _ in range(2000):
    s = d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))
    b.append(np.corrcoef(s.c_v05, s.doe05)[0, 1])
r_obs = np.corrcoef(d.c_v05, d.doe05)[0, 1]
print('raw r', round(r_obs, 3), 'boot CI', np.percentile(b, [2.5, 97.5]).round(3))
