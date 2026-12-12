"""Pass rushers: Combine first-step tracking vs in-game get-off and pressure."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from movelib import launch, forty_profile

D = 'data/nfl-big-data-bowl-2027/'
rng = np.random.default_rng(3)
pl = pd.read_csv(D + 'players.csv'); cr = pd.read_csv(D + 'combine_results.csv')
RUSH = ['DE', 'DT', 'NT', 'OLB']
ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[(ct.entity_type == 'PLAYER')].sort_values('time')
dl = ct[ct.drill_type.isin(['SKILL_DRILLS_DL', 'SKILL_DRILLS_LB'])]
print(dl.groupby('drill_name').event_id.nunique().sort_values(ascending=False).to_string())


def first_step(s):
    """Speed 0.3/0.5/1.0 s after movement starts and peak acceleration in the first second."""
    s = pd.Series(s).rolling(3, center=True, min_periods=1).mean().to_numpy()
    mv = np.flatnonzero(s > 0.5)
    if len(mv) == 0 or mv[0] + 11 > len(s):
        return None
    st = max(mv[0] - 1, 0); seg = s[st:]
    acc = np.gradient(seg) * 10
    return dict(v03=seg[3], v05=seg[5], v10=seg[10], acc1=acc[:10].max())


rows = []
for (ev, pid, drill), d in dl.groupby(['event_id', 'nfl_id', 'drill_name']):
    f = first_step(d.s.to_numpy())
    if f:
        rows.append(dict(nfl_id=int(pid), drill_name=drill, **f))
fs = pd.DataFrame(rows)
for c in ['v03', 'v05', 'v10', 'acc1']:
    fs[c + '_z'] = fs.groupby('drill_name')[c].transform(lambda v: (v - v.mean()) / v.std())
rows = []
for (ev, pid), d in ct[ct.drill_type == 'FORTY_YARD_DASH'].groupby(['event_id', 'nfl_id']):
    f = first_step(d.s.to_numpy()); p = forty_profile(d.x.to_numpy(), d.s.to_numpy())
    if f and p:
        rows.append(dict(nfl_id=int(pid), **{'f40_' + k: v for k, v in {**f, **p}.items()}))
f40 = pd.DataFrame(rows)


def split_half(df, col, min_n):
    a, b = [], []
    for _, d in df.dropna(subset=[col]).groupby('nfl_id'):
        if len(d) < min_n:
            continue
        i = rng.permutation(len(d)); h = len(d) // 2
        a.append(d[col].iloc[i[:h]].mean()); b.append(d[col].iloc[i[h:]].mean())
    r = np.corrcoef(a, b)[0, 1]
    return round(2 * r / (1 + r), 2), len(a)

prd = fs[fs.drill_name == 'PASS_RUSH_DRILL']
print('reliability (SB split-half):')
for c in ['v03', 'v05', 'v10', 'acc1']:
    print(f'  pass-rush drill {c}: {split_half(prd, c, 2)}   all DL drills {c}_z: {split_half(fs, c + "_z", 4)}   40 {c}: {split_half(f40, "f40_" + c, 2)}')

pp = pd.read_csv(D + 'player_play.csv', low_memory=False,
                 usecols=['game_id', 'play_id', 'nfl_id', 'player_get_off', 'time_to_pressure', 'sack', 'quick_pressure', 'blitzing'])
pp = pp[pp.player_get_off.notna()]
pp['pressure'] = pp.time_to_pressure.notna().astype(float)
pp['quick'] = (pp.time_to_pressure <= 2.5).astype(float)
pp['sack'] = pp.sack.fillna(0)
G = pp.groupby('nfl_id').agg(getoff=('player_get_off', 'mean'), getoff_med=('player_get_off', 'median'),
                             pressure=('pressure', 'mean'), quick=('quick', 'mean'), sack_rate=('sack', 'mean'),
                             rushes=('pressure', 'size'))
X = (pl[pl.nfl_position.isin(RUSH)].merge(cr, on=['nfl_id', 'draft_year'], how='left').set_index('nfl_id')
     .join(prd.groupby('nfl_id')[['v03', 'v05', 'v10', 'acc1']].mean().add_prefix('pr_'))
     .join(fs.groupby('nfl_id')[['v03_z', 'v05_z', 'v10_z', 'acc1_z']].mean().add_prefix('dl_'))
     .join(f40.groupby('nfl_id').mean()).join(G))
X['pick'] = X.draft_overall_pick.fillna(300)
X.to_parquet('data/rushers.parquet')
S = X[X.rushes >= 50]
print('rushers', len(X), 'with 50+ rushes', len(S), 'with pass-rush drill', S.pr_v05.notna().sum(), 'with 40 tracking', S.f40_v05.notna().sum())
print('game reliability getoff', split_half(pp.merge(pl[['nfl_id']], on='nfl_id'), 'player_get_off', 50),
      'pressure', split_half(pp, 'pressure', 50))


def boot(d, x, y, n=3000):
    d = d[[x, y]].dropna(); a, b = d[x].to_numpy(), d[y].to_numpy()
    r = np.corrcoef(a, b)[0, 1]
    bs = np.array([np.corrcoef(a[i], b[i])[0, 1] for i in (rng.integers(0, len(a), len(a)) for _ in range(n))])
    return r, np.percentile(bs, [2.5, 97.5]), max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / n), len(a)

feats = ['pr_v03', 'pr_v05', 'pr_v10', 'pr_acc1', 'dl_v03_z', 'dl_v05_z', 'dl_v10_z', 'dl_acc1_z',
         'f40_v03', 'f40_v05', 'f40_v10', 'f40_acc1', 'f40_top', 'f40_t90',
         'ten_yd_split', 'forty', 'three_cone', 'short_shuttle', 'vertical', 'broad_jump', 'bench_reps',
         'ngs_athleticism_score', 'combine_weight', 'pick']
for y in ['getoff', 'pressure', 'quick']:
    rows = []
    for f in feats:
        r, ci, p, n = boot(S, f, y)
        rows.append(dict(feature=f, r=r, lo=ci[0], hi=ci[1], p=p, n=n))
    T = pd.DataFrame(rows); T['p_holm'] = multipletests(T.p, method='holm')[1]
    print(f'\n== {y}'); print(T.round(3).to_string(index=False))
