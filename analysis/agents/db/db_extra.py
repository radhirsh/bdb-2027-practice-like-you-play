"""Extras: (a) top Combine->game pairs with the 40 as extra control; (b) DB-only repeated-CV: do Combine backpedal
measures add to pick+position+year+size for games started?"""
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedKFold
X = pd.read_parquet('analysis/agents/db/db_players.parquet')
def z(v): return (v - v.mean()) / v.std()
for c, g in [('c_v05', 'b_v05_adj'), ('c_bp_speed', 'b_speed_adj'), ('c_v10', 'b_v10_adj')]:
    d = X[X.n_bp >= 30][[c, g, 'safety', 'combine_weight', 'forty']].dropna()
    f = sm.OLS(z(d[g]), sm.add_constant(pd.DataFrame({'cz': z(d[c]), 's': d.safety, 'w': z(d.combine_weight), 'f40': z(d.forty)}))).fit(cov_type='HC3')
    print(c, g, 'n', len(d), 'beta|40', round(f.params.cz, 3), f.conf_int().loc['cz'].round(3).tolist(), 'p', round(f.pvalues.cz, 4))
H = pd.read_parquet('analysis/agents/db/hidden_players.parquet')
P = pd.read_parquet('analysis/agents/db/combine_bp_players.parquet')
CF = [c for c in P.columns if c.startswith('c45_') or c.startswith('c90_')]
D = H[H.pos.isin(['CB', 'S'])].join(P[CF], how='inner').join(pd.read_csv('data/nfl-big-data-bowl-2027/combine_results.csv').set_index('nfl_id')[['combine_weight', 'combine_height']])
print('DB n', len(D))
base = pd.DataFrame({'lp': np.log(D.pick), 'u': D.udfa, 's': (D.pos == 'S').astype(float), 'w': D.combine_weight, 'h': D.combine_height}).join(pd.get_dummies(D.draft_year, prefix='yr', dtype=float))
base = base.fillna(base.median())
full = base.join(D[CF].fillna(D[CF].median()))
y = D.y_gs.to_numpy()
sp = list(RepeatedKFold(n_splits=5, n_repeats=50, random_state=1).split(D))
def cv(M):
    A = M.to_numpy(float); pr = np.zeros((50, len(y)))
    for k, (tr, te) in enumerate(sp):
        pr[k // 5, te] = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30))).fit(A[tr], y[tr]).predict(A[te])
    return np.array([1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum() for p in pr])
a, b = cv(base), cv(full)
print(f'DB games started CV R2: base {a.mean():.3f}  +backpedal tracking {b.mean():.3f}  dR2 {np.mean(b-a):+.3f} (sd {np.std(b-a):.3f}, share>0 {(b>a).mean():.2f})')
