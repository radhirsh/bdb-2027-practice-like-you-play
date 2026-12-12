"""Hidden talent: do Combine tracking features predict career usage beyond draft pick + position (+ stopwatch)?
Honest out-of-sample: repeated 5-fold CV (50 repeats), identical folds across models, paired comparison."""
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedKFold
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

D = 'data/nfl-big-data-bowl-2027/'
V = pd.read_parquet('data/virtual_tests.parquet')
cs = pd.read_csv(D + 'player_career_successes.csv').set_index('nfl_id')
f40 = pd.read_parquet('data/combine_forty.parquet').groupby('nfl_id')[['v05', 'v10', 'v15', 'acc_peak', 'top', 't_top', 't90', 'fade']].mean().add_prefix('f40_')
stp = pd.read_parquet('data/combine_stops.parquet').groupby('nfl_id')[['peak_decel_z', 'stop_dist_z', 'stop_time_z']].mean().add_prefix('stop_')
X = V.join(cs[['career_offensive_snaps', 'career_defensive_snaps', 'career_games_started', 'career_games_active']]).join(f40).join(stp)
posmap = {'G': 'OL', 'T': 'OL', 'C': 'OL', 'DT': 'DL', 'NT': 'DL', 'DE': 'EDGE', 'OLB': 'EDGE', 'ILB': 'LB', 'MLB': 'LB',
          'SS': 'S', 'FS': 'S', 'DB': 'S', 'RB': 'WR', 'FB': 'TE'}
X['pos'] = X.nfl_position.map(posmap).fillna(X.nfl_position)
X['udfa'] = X.draft_overall_pick.isna().astype(float)
X['pick'] = X.draft_overall_pick.fillna(262)
X['log_pick'] = np.log(X.pick)
X['seasons'] = 2026 - X.draft_year  # 2023 class -> 3 seasons
X['y_gs'] = np.log1p(X.career_games_started)
X['snaps'] = X.career_offensive_snaps + X.career_defensive_snaps
X['y_snap'] = np.log1p(X.snaps / X.seasons)      # snaps per available season
TRK = ['drill_v03', 'drill_v05', 'drill_v10', 'drill_acc1', 'drill_smax', 'drill_amax', 'drill_dmax'] + list(f40.columns) + list(stp.columns)
STW = ['forty', 'ten_yd_split', 'vertical', 'broad_jump', 'three_cone', 'short_shuttle', 'bench_reps']

def design(cols, miss=True):
    M = X[cols].copy()
    for c in cols:
        if M[c].isna().any():
            if miss: M[c + '_na'] = M[c].isna().astype(float)
            M[c] = M[c].fillna(M.groupby(X.pos)[c].transform('median')).fillna(M[c].median())
    return M
base_cols = ['log_pick', 'udfa', 'combine_weight', 'combine_height']
dums = pd.get_dummies(X.pos, prefix='pos', dtype=float).join(pd.get_dummies(X.draft_year, prefix='yr', dtype=float))
MOD = {'B: pick+pos+year+size': pd.concat([design(base_cols), dums], axis=1)}
MOD['B+stopwatch'] = pd.concat([MOD['B: pick+pos+year+size'], design(STW)], axis=1)
MOD['B+tracking'] = pd.concat([MOD['B: pick+pos+year+size'], design(TRK)], axis=1)
MOD['B+stopwatch+tracking'] = pd.concat([MOD['B+stopwatch'], design(TRK)], axis=1)

rkf = RepeatedKFold(n_splits=5, n_repeats=50, random_state=7)
splits = list(rkf.split(X))
res, oof = {}, {}
for yname in ['y_gs', 'y_snap']:
    y = X[yname].to_numpy()
    for mname, M in MOD.items():
        A = M.to_numpy(float); r2s = []; pred = np.zeros((50, len(y)))
        for k, (tr, te) in enumerate(splits):
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30))).fit(A[tr], y[tr])
            pred[k // 5, te] = m.predict(A[te])
        for r in range(50):
            r2s.append(1 - ((y - pred[r]) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        res[(yname, mname)] = np.array(r2s); oof[(yname, mname)] = pred.mean(0)
rows = []
for yname in ['y_gs', 'y_snap']:
    for mname in MOD:
        r = res[(yname, mname)]
        rows.append(dict(outcome=yname, model=mname, cv_R2=r.mean(), sd=r.std()))
    for a, b in [('B: pick+pos+year+size', 'B+tracking'), ('B+stopwatch', 'B+stopwatch+tracking'), ('B: pick+pos+year+size', 'B+stopwatch')]:
        d = res[(yname, b)] - res[(yname, a)]
        rows.append(dict(outcome=yname, model=f'dR2 {b} - {a}', cv_R2=d.mean(), sd=d.std(), share_pos=(d > 0).mean()))
T = pd.DataFrame(rows); print(T.round(4).to_string(index=False)); T.to_csv('analysis/agents/db/hidden_cv.csv', index=False)

# single-feature incremental tests (in-sample OLS, HC3) beyond baseline + stopwatch, Holm across features x outcomes
Bm = MOD['B+stopwatch']
rows = []
for yname in ['y_gs', 'y_snap']:
    for f in TRK:
        have = X[f].notna()
        Z = sm.add_constant(pd.concat([Bm[have], ((X.loc[have, f] - X.loc[have, f].mean()) / X.loc[have, f].std()).rename(f)], axis=1).loc[:, lambda d: d.std() > 0].assign(const=1.0))
        fit = sm.OLS(X.loc[have, yname], Z).fit(cov_type='HC3')
        ci = fit.conf_int().loc[f]
        rows.append(dict(outcome=yname, feature=f, n=int(have.sum()), beta_per_sd=fit.params[f], lo=ci[0], hi=ci[1], p=fit.pvalues[f]))
F = pd.DataFrame(rows); F['p_holm'] = multipletests(F.p, method='holm')[1]
print(F.sort_values('p').round(4).head(12).to_string(index=False)); F.to_csv('analysis/agents/db/hidden_features.csv', index=False)

# residual analysis: who outplayed their draft slot (out-of-fold residual from B+stopwatch on games started)
X['pred_gs'] = oof[('y_gs', 'B+stopwatch')]; X['resid_gs'] = X.y_gs - X.pred_gs
late = X[(X.draft_round >= 5) | (X.udfa == 1)].copy()
late['hit'] = late.resid_gs >= late.resid_gs.quantile(0.8)
top = late.sort_values('resid_gs', ascending=False).head(15)
print('\nTop late-round/UDFA over-performers (out-of-fold residual, log1p games started):')
print(top[['display_name', 'nfl_position', 'draft_year', 'draft_round', 'pick', 'career_games_started', 'snaps', 'resid_gs']].round(2).to_string())
rows = []
for f in TRK + STW:
    a, b = late.loc[late.hit, f].dropna(), late.loc[~late.hit, f].dropna()
    # compare within-position z-scores to avoid position mix
    zz = (X[f] - X.groupby('pos')[f].transform('mean')) / X.groupby('pos')[f].transform('std')
    za, zb = zz[late.index[late.hit]].dropna(), zz[late.index[~late.hit]].dropna()
    if len(za) < 8: continue
    t = stats.mannwhitneyu(za, zb)
    rows.append(dict(feature=f, n_hit=len(za), n_rest=len(zb), z_hit=za.mean(), z_rest=zb.mean(), diff=za.mean() - zb.mean(), p=t.pvalue))
H = pd.DataFrame(rows); H['p_holm'] = multipletests(H.p, method='holm')[1]
print(H.sort_values('p').round(3).to_string(index=False)); H.to_csv('analysis/agents/db/hidden_overperformers_traits.csv', index=False)
print('late n', len(late), 'hits', late.hit.sum())
# correlation of residual with tracking features among late picks (within-pos z)
X[['display_name', 'pos', 'draft_year', 'draft_round', 'pick', 'udfa', 'career_games_started', 'snaps', 'y_gs', 'pred_gs', 'resid_gs'] + TRK + STW].to_parquet('analysis/agents/db/hidden_players.parquet')
