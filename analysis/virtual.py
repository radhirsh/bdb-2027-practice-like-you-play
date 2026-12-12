"""Virtual testing: rebuild skipped Combine tests from position-drill tracking.

Every prospect runs position drills; many skip the 40, 3-cone or shuttle. Each drill attempt gives movement
summaries (first step, top speed, peak acceleration/braking); these are z-scored within the drill, averaged per
player and used, with size and position, to predict the stopwatch tests. Cross-validated by player.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

D = 'data/nfl-big-data-bowl-2027/'
pl = pd.read_csv(D + 'players.csv'); cr = pd.read_csv(D + 'combine_results.csv')
ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[(ct.entity_type == 'PLAYER') & ct.drill_type.str.startswith('SKILL_DRILLS')].sort_values('time')


def summary(s):
    s = pd.Series(s).rolling(3, center=True, min_periods=1).mean().to_numpy()
    mv = np.flatnonzero(s > 0.5)
    if len(mv) == 0 or mv[0] + 11 > len(s):
        return None
    seg = s[max(mv[0] - 1, 0):]
    acc = np.gradient(s) * 10
    return dict(v03=seg[3], v05=seg[5], v10=seg[10], acc1=(np.gradient(seg) * 10)[:10].max(),
                smax=s.max(), amax=acc.max(), dmax=-acc.min())


rows = []
for (ev, pid, drill), d in ct.groupby(['event_id', 'nfl_id', 'drill_name']):
    f = summary(d.s.to_numpy())
    if f:
        rows.append(dict(nfl_id=int(pid), drill_name=drill, **f))
A = pd.DataFrame(rows)
F = ['v03', 'v05', 'v10', 'acc1', 'smax', 'amax', 'dmax']
for c in F:
    A[c] = A.groupby('drill_name')[c].transform(lambda v: (v - v.mean()) / v.std())
T = A.groupby('nfl_id')[F].mean().add_prefix('drill_').join(A.groupby('nfl_id').size().rename('n_drills'))
X = pl.merge(cr, on=['nfl_id', 'draft_year'], how='left').set_index('nfl_id').join(T, how='inner')
X['grp'] = X.combine_position.fillna(X.nfl_position)
print('players with position-drill tracking:', len(X), ' attempts:', len(A))
TESTS = ['ten_yd_split', 'forty', 'three_cone', 'short_shuttle', 'vertical', 'broad_jump']
print('skipped (share of these players):', {t: f'{X[t].isna().mean():.0%}' for t in TESTS})
num = ['combine_height', 'combine_weight'] + ['drill_' + c for c in F]
dums = pd.get_dummies(X.grp, prefix='pos', dtype=float)
M = pd.concat([X[num], dums], axis=1)
M = M.fillna(M.median())
base = pd.concat([X[['combine_height', 'combine_weight']], dums], axis=1).fillna(M.median())
kf = KFold(5, shuffle=True, random_state=0)
out = {}
for t in TESTS:
    have = X[t].notna()
    y = X.loc[have, t]
    def cv(mat):
        mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        p = cross_val_predict(mdl, mat[have], y, cv=kf)
        return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), p
    r2b, _ = cv(base)
    r2, p = cv(M)
    mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))).fit(M[have], y)
    virt = pd.Series(mdl.predict(M), index=X.index)
    virt[have] = p  # out-of-fold for players who ran it
    X['virt_' + t] = virt
    out[t] = (r2b, r2, have.sum())
    print(f'{t:14s} CV R2 size+position = {r2b:.2f}  + drill tracking = {r2:.2f}  (n = {have.sum()}, '
          f'MAE {np.abs(y - p).mean():.3f})')
X.to_parquet('data/virtual_tests.parquet')
