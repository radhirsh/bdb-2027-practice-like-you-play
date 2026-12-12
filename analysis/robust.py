"""Robustness of the build-up time (c_t90) -> separation link."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

D = 'data/nfl-big-data-bowl-2027/'
rng = np.random.default_rng(5)
X = pd.read_parquet('data/players_features.parquet').reset_index()
X['is_te'] = (X.nfl_position == 'TE').astype(int)
S = X[(X.routes >= 40) & X.c_t90.notna()].copy()
print('players', len(S), 'TE', S.is_te.sum())
print(S[['c_t90', 'c_top', 'forty', 'ten_yd_split', 'combine_weight', 'c_v05', 'c_v10', 'soe']].corr().round(2).to_string())

z = lambda v: (v - v.mean()) / v.std()
for f in ['soe ~ z(c_t90)', 'soe ~ z(c_t90) + z(forty)', 'soe ~ z(c_t90) + z(forty) + z(c_top)',
          'soe ~ z(c_t90) + z(forty) + z(combine_weight) + is_te',
          'soe ~ z(c_t90) + z(forty) + z(combine_weight) + is_te + np.log(pick) + C(draft_year)']:
    m = smf.wls(f, data=S, weights=np.sqrt(S.routes)).fit(cov_type='HC3')
    print(f'{f:80s} b(t90)={m.params["z(c_t90)"]:+.3f} se={m.bse["z(c_t90)"]:.3f} p={m.pvalues["z(c_t90)"]:.4f} R2={m.rsquared:.2f} n={int(m.nobs)}')

print('\nwithin draft class / position:')
for k, d in list(S.groupby('draft_year')) + list(S.groupby('nfl_position')):
    print(f'  {k}: r={np.corrcoef(d.c_t90, d.soe)[0, 1]:+.2f} n={len(d)}')

# Route depth: separation over expected by route family
pl = pd.read_csv(D + 'players.csv')
pp = pd.read_csv(D + 'player_play.csv', low_memory=False)
pp = pp[pp.separation_at_pass_forward.notna() & pp.route_ran.notna()].merge(pl[['nfl_id', 'nfl_position']], on='nfl_id')
pp = pp[pp.nfl_position.isin(['WR', 'TE'])].copy()
pp['cov'] = pp.team_coverage_man_zone.fillna('UNK')
pp['cush'] = pp.cushion.fillna(pp.cushion.median())
pp['drop'] = pp.dropback_duration.fillna(pp.dropback_duration.median())
pp['lup'] = pp.lined_up_position.fillna('UNK')
fit = smf.ols('separation_at_pass_forward ~ C(route_ran) * C(cov) + cush + drop + I(drop**2) + C(lup)'
              ' + C(down) + yards_to_go', data=pp).fit()
pp['soe'] = fit.resid
FAM = {'GO': 'vertical', 'POST': 'vertical', 'CORNER': 'vertical', 'WHEEL': 'vertical',
       'IN': 'intermediate', 'OUT': 'intermediate', 'CROSS': 'intermediate',
       'SLANT': 'short', 'HITCH': 'short', 'FLAT': 'short', 'SCREEN': 'short', 'ANGLE': 'short'}
pp['fam'] = pp.route_ran.map(FAM)
pp['man'] = pp['cov'].eq('MAN_COVERAGE').map({True: 'man', False: 'zone/other'})
pp = pp.merge(S[['nfl_id', 'c_t90', 'forty']], on='nfl_id')
pp['t90z'] = z(pp.c_t90); pp['fz'] = z(pp.forty)
print('\nPlay-level: separation over expected ~ build-up time (+40 time), clustered by player')
for col in ['fam', 'man']:
    for k, d in pp.groupby(col):
        m = smf.ols('soe ~ t90z + fz', data=d).fit(cov_type='cluster', cov_kwds={'groups': d.nfl_id})
        print(f'  {col}={k:12s} b={m.params.t90z:+.3f} yd per SD  [{m.conf_int().loc["t90z", 0]:+.3f},{m.conf_int().loc["t90z", 1]:+.3f}] routes={len(d)}')
pp[['nfl_id', 'route_ran', 'fam', 'man', 'soe', 'separation_at_pass_forward', 'target', 'rec_yards', 'pass_result']].to_parquet('data/routes_soe.parquet')

# Game mechanism: late acceleration after the snap on vertical routes (speed 2.5 s minus 1.5 s after the snap)
g = pd.read_parquet('data/route_frames.parquet')
keys = pp[pp.fam == 'vertical'][['nfl_id']].drop_duplicates()
g = g[g.nfl_id.isin(S.nfl_id)]
g = g.merge(pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'route_ran']),
            on=['game_id', 'play_id', 'nfl_id'])
g = g[g.route_ran.isin(['GO', 'POST', 'CORNER'])].sort_values(['game_id', 'play_id', 'nfl_id', 'time'])
rows = []
for (gid, play, pid), d in g.groupby(['game_id', 'play_id', 'nfl_id'], sort=False):
    ev = d.event.to_numpy(); sn = np.flatnonzero(ev == 'ball_snap')
    if len(sn) == 0 or sn[0] + 31 > len(d):
        continue
    s = d.s.to_numpy()[sn[0]:]
    top = s[:31].max()
    t90 = np.flatnonzero(s[:31] >= 0.9 * top)[0] / 10
    rows.append(dict(nfl_id=pid, late=s[25] - s[15], g_t90=t90, g_top3=top))
L = pd.DataFrame(rows).groupby('nfl_id').mean().join(S.set_index('nfl_id')[['c_t90', 'soe', 'forty']])
print(f'\nVertical routes ({len(rows)}): Combine build-up time vs game measures')
for c in ['late', 'g_t90', 'g_top3']:
    d = L[[c, 'c_t90']].dropna()
    print(f'  c_t90 -> {c}: r={np.corrcoef(d[c], d.c_t90)[0, 1]:+.2f} n={len(d)};  {c} -> soe r={np.corrcoef(L.dropna()[c], L.dropna().soe)[0, 1]:+.2f}')
L.to_parquet('data/vertical_profile.parquet')
