"""Which pressure-over-expected control erases tau's effect? Also tau vs alignment and team quality."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
D = 'data/nfl-big-data-bowl-2027/'; OUT = 'analysis/agents/debate/B/'
z = lambda v: (v - v.mean()) / v.std()
P = pd.read_parquet(OUT + 'rushers_B.parquet')
pp = pd.read_csv(D + 'player_play.csv', low_memory=False, usecols=['game_id', 'play_id', 'nfl_id', 'team_abbr', 'lined_up_position',
                 'player_get_off', 'time_to_pressure', 'blitzing', 'dropback_duration'])
qb = pp[pp.dropback_duration.notna()].groupby(['game_id', 'play_id']).dropback_duration.max()
gm = pd.read_csv(D + 'games.csv')[['game_id', 'season']]
pr = pp[pp.player_get_off.notna()].drop(columns='dropback_duration').merge(qb.rename('drop'), on=['game_id', 'play_id'], how='left').merge(gm, on='game_id')
pr['pressure'] = pr.time_to_pressure.notna().astype(float); pr['blitz'] = pr.blitzing.fillna(False).astype(int)
pr['drop'] = pr['drop'].fillna(pr['drop'].median()).clip(0, 6); pr['ts'] = pr.team_abbr + pr.season.astype(str); pr['pos'] = pr.lined_up_position.fillna('NA')
specs = {'none': '1', 'drop+blitz': 'blitz + drop + I(drop**2)', '+team-season': 'C(ts) + blitz + drop + I(drop**2)',
         '+alignment': 'C(pos) + blitz + drop + I(drop**2)', 'all': 'C(ts) + C(pos) + blitz + drop + I(drop**2)'}
for k, f in specs.items():
    m = smf.ols('pressure ~ ' + f, pr).fit(); pr['r'] = pr.pressure - m.fittedvalues
    d = P[P.rushes >= 50].join(pr.groupby('nfl_id').r.mean().rename('y')).dropna(subset=['y', 'tau', 'forty', 'combine_weight']).copy()
    for c in ['y', 'tau', 'forty', 'combine_weight']: d[c + '_z'] = d.groupby('grp')[c].transform(z)
    mm = smf.ols('y_z ~ C(grp)+forty_z+combine_weight_z+tau_z', d).fit(cov_type='HC3')
    print(f'{k:14s} b_tau={mm.params.tau_z:+.3f} p={mm.pvalues.tau_z:.4f} n={len(d)}')
# alignment mix & team quality vs tau
w = pr.groupby('nfl_id').pos.agg(lambda s: s.value_counts(normalize=True).to_dict())
pos_share = pd.DataFrame(w.tolist(), index=w.index).fillna(0)
pr['team_rate'] = pr.groupby('ts').pressure.transform('mean')
X = P[P.rushes >= 50].join(pos_share).join(pr.groupby('nfl_id')[['team_rate', 'blitz', 'drop']].mean())
for c in ['team_rate', 'blitz', 'drop'] + [c for c in pos_share.columns if pos_share[c].mean() > 0.03]:
    d = X.dropna(subset=['tau', c]); r = np.corrcoef(d.groupby('grp').tau.transform(z), d[c])[0, 1]
    print(f'  within-grp r(tau, {c}) = {r:+.2f}  n={len(d)}')
# leave-self-out team-season context (team FE above also absorbs the rookie's own reps)
print('\nleave-self-out team-season pressure rate as player-level covariate:')
tsum = pr.groupby('ts').pressure.agg(['sum', 'count'])
pr['ts_loo'] = (pr.ts.map(tsum['sum']) - pr.groupby(['ts', 'nfl_id']).pressure.transform('sum')) / \
               (pr.ts.map(tsum['count']) - pr.groupby(['ts', 'nfl_id']).pressure.transform('count'))
m = smf.ols('pressure ~ C(pos) + blitz + drop + I(drop**2)', pr).fit(); pr['r'] = pr.pressure - m.fittedvalues
d = P[P.rushes >= 50].join(pr.groupby('nfl_id')[['r', 'ts_loo']].mean()).dropna(subset=['r', 'tau', 'forty', 'combine_weight']).copy()
for c in ['r', 'tau', 'forty', 'combine_weight', 'ts_loo']: d[c + '_z'] = d.groupby('grp')[c].transform(z)
mm = smf.ols('r_z ~ C(grp)+forty_z+combine_weight_z+ts_loo_z+tau_z', d).fit(cov_type='HC3')
print(f'  b_tau={mm.params.tau_z:+.3f} [{mm.conf_int().loc["tau_z"][0]:+.3f},{mm.conf_int().loc["tau_z"][1]:+.3f}] p={mm.pvalues.tau_z:.4f}; '
      f'b_ts_loo={mm.params.ts_loo_z:+.3f} p={mm.pvalues.ts_loo_z:.4f} n={len(d)}')
