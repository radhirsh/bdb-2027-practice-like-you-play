"""Offensive line: lateral change of direction in Combine drills vs pressure allowed in games."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

D = 'data/nfl-big-data-bowl-2027/'
rng = np.random.default_rng(9)
pl = pd.read_csv(D + 'players.csv'); cr = pd.read_csv(D + 'combine_results.csv')
ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[(ct.entity_type == 'PLAYER') & (ct.drill_type == 'SKILL_DRILLS_OL')].sort_values('time')
ct['drill'] = ct.drill_name.str.replace('PASS_PRO-MIRROR_DRILL', 'PASS_PRO_MIRROR_DRILL')
LAT = ['PASS_PRO_MIRROR_DRILL', 'FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE', 'PASS_RUSH_DROP']


def lateral(x, y):
    """Movement along the drill's main axis: speed, acceleration and how fast the player reverses direction."""
    P = np.c_[x - x.mean(), y - y.mean()]
    axis = np.linalg.svd(P, full_matrices=False)[2][0]
    u = pd.Series(P @ axis).rolling(3, center=True, min_periods=1).mean().to_numpy()
    v = np.gradient(u) * 10
    a = np.gradient(v) * 10
    vmax = np.abs(v).max()
    if vmax < 1.0 or len(v) < 15:
        return None
    # a reversal: |v| drops from >=50% of vmax in one direction and reaches >=50% of vmax in the other
    thr = 0.5 * vmax
    rev, last = [], None
    for i in range(len(v)):
        if abs(v[i]) >= thr:
            sgn = np.sign(v[i])
            if last is not None and sgn != last[0]:
                rev.append((i - last[1]) / 10)
            last = (sgn, i)
    return dict(lat_vmax=vmax, lat_amax=np.abs(a).max(),
                rev_time=np.median(rev) if rev else np.nan, n_rev=len(rev))


rows = []
for (ev, pid, drill), d in ct[ct.drill.isin(LAT)].groupby(['event_id', 'nfl_id', 'drill']):
    f = lateral(d.x.to_numpy(), d.y.to_numpy())
    if f:
        rows.append(dict(nfl_id=int(pid), drill=drill, **f))
A = pd.DataFrame(rows)
print(A.groupby('drill')[['lat_vmax', 'lat_amax', 'rev_time', 'n_rev']].median().round(2))
F = ['lat_vmax', 'lat_amax', 'rev_time']
for c in F:
    A[c + '_z'] = A.groupby('drill')[c].transform(lambda v: (v - v.mean()) / v.std())


def split_half(df, col, min_n):
    a, b = [], []
    for _, d in df.dropna(subset=[col]).groupby('nfl_id'):
        if len(d) < min_n:
            continue
        i = rng.permutation(len(d)); h = len(d) // 2
        a.append(d[col].iloc[i[:h]].mean()); b.append(d[col].iloc[i[h:]].mean())
    r = np.corrcoef(a, b)[0, 1]
    return round(2 * r / (1 + r), 2), len(a)

for c in F:
    print('reliability', c, split_half(A, c + '_z', 3))

pp = pd.read_csv(D + 'player_play.csv', low_memory=False)
pp = pp[pp.peak_pressure_probability_allowed.notna()].copy()
pp['season'] = pp.game_id.astype(str).str[:4]
pp['drop'] = pp.dropback_duration.fillna(pp.dropback_duration.median())
pp['rushers'] = pp.pass_rushers_encountered.fillna(1)
pp['pa'] = pp.pressure_allowed.astype(float)
for y in ['peak_pressure_probability_allowed', 'pa']:
    m = smf.ols(f'{y} ~ drop + I(drop**2) + rushers + C(team_abbr):C(season) + C(down) + yards_to_go', data=pp).fit()
    pp[y + '_oe'] = pp[y] - m.fittedvalues
G = pp.groupby('nfl_id').agg(ppa_oe=('peak_pressure_probability_allowed_oe', 'mean'),
                             pa_oe=('pa_oe', 'mean'), pa_rate=('pa', 'mean'), pass_pro=('pa', 'size'))
X = (pl[pl.nfl_position.isin(['T', 'G', 'C'])].merge(cr, on=['nfl_id', 'draft_year'], how='left').set_index('nfl_id')
     .join(A.groupby('nfl_id')[[c + '_z' for c in F]].mean()).join(G))
X['pick'] = X.draft_overall_pick.fillna(300)
S = X[X.pass_pro >= 100].copy()
print('OL', len(X), 'with 100+ pass-pro snaps', len(S), 'with lateral drills', S.lat_vmax_z.notna().sum())
print('game reliability ppa', split_half(pp, 'peak_pressure_probability_allowed_oe', 100))
z = lambda v: (v - v.mean()) / v.std()
feats = ['lat_vmax_z', 'lat_amax_z', 'rev_time_z', 'ten_yd_split', 'forty', 'three_cone', 'short_shuttle',
         'broad_jump', 'vertical', 'bench_reps', 'arm_length', 'ngs_athleticism_score', 'pick']
for y in ['ppa_oe', 'pa_oe']:
    rows = []
    for f in feats:
        d = S[[f, y, 'combine_weight', 'nfl_position', 'pass_pro']].dropna().copy()
        d['f'] = z(d[f])
        m = smf.wls(f'{y} ~ f + combine_weight + C(nfl_position)', data=d, weights=np.sqrt(d.pass_pro)).fit(cov_type='HC3')
        rows.append(dict(feature=f, b_per_sd=m.params.f, p=m.pvalues.f, n=len(d), r_raw=np.corrcoef(d[f], d[y])[0, 1]))
    T = pd.DataFrame(rows); T['p_holm'] = multipletests(T.p, method='holm')[1]
    print('\n==', y, '(controls: weight, T/G/C)'); print(T.round(4).to_string(index=False))
X.to_parquet('data/oline.parquet')
