"""Cut Efficiency over Expected (CEOE) in the Combine and in games, and its link to separation."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

D = 'data/nfl-big-data-bowl-2027/'
rng = np.random.default_rng(7)
cc = pd.read_parquet('data/combine_cuts.parquet')
gc = pd.read_parquet('data/game_cuts.parquet')
pl = pd.read_csv(D + 'players.csv')
cr = pd.read_csv(D + 'combine_results.csv')
cs = pd.read_csv(D + 'player_career_successes.csv')


def ceoe(df, group):
    """Residual speed retention after the turn angle and entry speed, within each route type."""
    out = df.copy()
    f = f'retention ~ C({group}) * (turn + I(turn**2)) + C({group}):entry_speed'
    fit = smf.ols(f, data=out).fit()
    out['ceoe'] = fit.resid
    out['decel_z'] = out.groupby(group).decel.transform(lambda v: (v - v.mean()) / v.std())
    out['exit_z'] = out.groupby(group).exit_gain.transform(lambda v: (v - v.mean()) / v.std())
    print(f'{group}: R^2 of turn+speed on retention = {fit.rsquared:.2f}, n = {len(out)}')
    return out


cc = ceoe(cc, 'drill_name')
gc = ceoe(gc, 'route_ran')

# Reliability: split each player's attempts into two halves and correlate the halves
def split_half(df, col, min_n=4):
    a, b = [], []
    for _, d in df.groupby('nfl_id'):
        if len(d) < min_n:
            continue
        idx = rng.permutation(len(d))
        h = len(d) // 2
        a.append(d[col].iloc[idx[:h]].mean())
        b.append(d[col].iloc[idx[h:]].mean())
    r = np.corrcoef(a, b)[0, 1]
    return r, 2 * r / (1 + r), len(a)

for col in ['ceoe', 'decel_z', 'exit_z']:
    r, sb, n = split_half(cc, col)
    r2, sb2, n2 = split_half(gc, col, 20)
    print(f'reliability {col}: combine r={r:.2f} (SB {sb:.2f}, n={n}); games r={r2:.2f} (SB {sb2:.2f}, n={n2})')

cp = cc.groupby('nfl_id').agg(c_ceoe=('ceoe', 'mean'), c_decel=('decel_z', 'mean'),
                               c_exit=('exit_z', 'mean'), c_n=('ceoe', 'size'))
gp = gc.groupby('nfl_id').agg(g_ceoe=('ceoe', 'mean'), g_decel=('decel_z', 'mean'),
                               g_exit=('exit_z', 'mean'), g_n=('ceoe', 'size'))

# Separation over expected: separation at the throw after route, alignment, coverage, cushion and timing
pp = pd.read_csv(D + 'player_play.csv', low_memory=False)
pp = pp[pp.separation_at_pass_forward.notna() & pp.route_ran.notna()].merge(
    pl[['nfl_id', 'nfl_position']], on='nfl_id')
pp = pp[pp.nfl_position.isin(['WR', 'TE'])]
pp['cov'] = pp.team_coverage_man_zone.fillna('UNK')
pp['cush'] = pp.cushion.fillna(pp.cushion.median())
pp['drop'] = pp.dropback_duration.fillna(pp.dropback_duration.median())
sep = smf.ols('separation_at_pass_forward ~ C(route_ran) * C(cov) + cush + drop + I(drop**2)'
              ' + C(lined_up_position) + C(down) + yards_to_go + in_motion_at_ball_snap', data=pp).fit()
pp['soe'] = sep.resid
print(f'separation context model R^2 = {sep.rsquared:.2f}, routes = {len(pp)}')
so = pp.groupby('nfl_id').agg(soe=('soe', 'mean'), routes=('soe', 'size'))
r, sb, n = split_half(pp.rename(columns={'soe': 'x'}), 'x', 40)
print(f'reliability SOE: r={r:.2f} (SB {sb:.2f}, n={n})')

P = (pl.merge(cr, on=['nfl_id', 'draft_year'], how='left').merge(cs, on='nfl_id', how='left')
     .merge(cp, on='nfl_id', how='left').merge(gp, on='nfl_id', how='left').merge(so, on='nfl_id', how='left'))
P = P[P.nfl_position.isin(['WR', 'TE'])].copy()
P['pick'] = P.draft_overall_pick.fillna(300)
P.to_parquet('data/players_wr_te.parquet')
print('WR/TE players', len(P), 'with combine cuts', P.c_ceoe.notna().sum(),
      'with combine+game cuts', (P.c_ceoe.notna() & P.g_ceoe.notna()).sum(),
      'with combine cuts + SOE (>=40 routes)', (P.c_ceoe.notna() & (P.routes >= 40)).sum())


def boot_r(x, y, n=4000):
    m = x.notna() & y.notna()
    x, y = x[m].to_numpy(), y[m].to_numpy()
    r = np.corrcoef(x, y)[0, 1]
    bs = [np.corrcoef(x[i], y[i])[0, 1] for i in (rng.integers(0, len(x), len(x)) for _ in range(n))]
    return r, np.percentile(bs, [2.5, 97.5]), len(x)

Q = P[P.g_n >= 15]
print('\nTranslation: Combine measure vs the same measure in games (players with >=15 game cuts)')
for c in ['c_ceoe', 'c_decel', 'c_exit', 'three_cone', 'short_shuttle', 'forty', 'ngs_athleticism_score']:
    for g in ['g_ceoe', 'g_decel', 'g_exit']:
        r, ci, n = boot_r(Q[c], Q[g])
        print(f'  {c:22s} -> {g:8s} r={r:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={n}')

S = P[P.routes >= 40]
print('\nOutcome: separation over expected (players with >=40 routes)')
for c in ['c_ceoe', 'c_decel', 'c_exit', 'three_cone', 'short_shuttle', 'forty', 'ten_yd_split',
          'ngs_athleticism_score', 'pick', 'g_ceoe', 'g_decel', 'g_exit']:
    r, ci, n = boot_r(S[c], S.soe)
    print(f'  {c:22s} r={r:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={n}')
