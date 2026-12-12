"""Which Combine speed predicts game speed: the 40 or the position drills?"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

D = 'data/nfl-big-data-bowl-2027/'
rng = np.random.default_rng(2)
pl = pd.read_csv(D + 'players.csv'); cr = pd.read_csv(D + 'combine_results.csv')
ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[(ct.entity_type == 'PLAYER') & ct.drill_type.str.startswith('SKILL_DRILLS')].sort_values('time')
ct['s3'] = ct.groupby('event_id').s.transform(lambda v: v.rolling(3, center=True, min_periods=3).mean())
att = ct.groupby(['event_id', 'nfl_id', 'drill_name']).s3.max().rename('smax').reset_index()
att = att[att.smax < 12.5]
att['smax_z'] = att.groupby('drill_name').smax.transform(lambda v: (v - v.mean()) / v.std())
dr = att.groupby('nfl_id').agg(drill_top=('smax', 'max'), drill_z=('smax_z', 'mean'), drill_n=('smax', 'size'))

gs = pd.read_parquet('data/game_speed_ratio.parquet')
gp = gs.groupby('nfl_id').agg(g_top=('game_top', 'mean'), g_max=('game_top', 'max'), g_games=('game_top', 'size'),
                              grp=('grp', 'first'), c_top=('c_top', 'first'))
X = gp.join(dr).join(pl.set_index('nfl_id')[['draft_overall_pick']]).join(
    cr.set_index('nfl_id')[['forty', 'ten_yd_split', 'combine_weight', 'combine_height', 'three_cone', 'short_shuttle']])
X = X[X.g_games >= 5]
X.to_parquet('data/speed_players.parquet')
print('players with 5+ games:', len(X))
print('\nr with game speed (mean of per-game top speed), within group:')
rows = []
for g, d in X.groupby('grp'):
    if len(d) < 20:
        continue
    row = dict(grp=g, n=len(d))
    for c in ['c_top', 'forty', 'drill_top', 'drill_z', 'combine_weight']:
        dd = d[[c, 'g_top']].dropna()
        row[c] = np.corrcoef(dd[c], dd.g_top)[0, 1] if len(dd) > 10 else np.nan
        row['n_' + c] = len(dd)
    rows.append(row)
print(pd.DataFrame(rows).round(2).to_string(index=False))

z = lambda v: (v - v.mean()) / v.std()
d = X.dropna(subset=['forty', 'drill_z', 'grp']).copy()
for c in ['forty', 'drill_z', 'drill_top', 'combine_weight']:
    d[c + 'Z'] = d.groupby('grp')[c].transform(z)
print(f'\nPooled within-group models (n={len(d)}, players who ran the 40):')
for f in ['g_top ~ C(grp)', 'g_top ~ C(grp) + fortyZ', 'g_top ~ C(grp) + drill_zZ',
          'g_top ~ C(grp) + fortyZ + drill_zZ', 'g_top ~ C(grp) + fortyZ + drill_zZ + combine_weightZ']:
    m = smf.wls(f, d, weights=np.sqrt(d.g_games)).fit(cov_type='HC3')
    coefs = ', '.join(f'{k}={m.params[k]:+.3f} (p={m.pvalues[k]:.3g})' for k in m.params.index if k.endswith('Z'))
    print(f'  {f:55s} R2={m.rsquared:.3f}  {coefs}')
nf = X[X.forty.isna() & X.drill_z.notna()]
print(f'\nplayers who skipped the 40 but have drill speed: {len(nf)} of {X.forty.isna().sum()} skippers')
