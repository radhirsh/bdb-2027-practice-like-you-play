"""A4: does drive matter for coverage outcomes? (a) play level: the play's drive-over-expected vs closing on the catch point,
arrival separation, completion, EPA. (b) player level: a DB's DOE trait vs his catch-point closing over expected."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf, statsmodels.api as sm
K = pd.read_parquet('analysis/agents/debate/A/a3_catchpoint.parquet')
G = pd.read_parquet('analysis/agents/debate/A/a2_game_doe_plays.parquet')[['game_id', 'play_id', 'nfl_id', 'doe', 'b_v05_doe', 'b_speed', 'b_turn', 'b_before_pf', 'cov', 'mz']]
pl = pd.read_csv('data/nfl-big-data-bowl-2027/players.csv').set_index('nfl_id')
K['comp'] = (K.pass_result == 'C').astype(float); K['pl'] = K.pass_length.fillna(K.pass_length.median())
K['closing'] = K.sep_fwd - K.sep_arr
M = K.merge(G, on=['game_id', 'play_id', 'nfl_id'], how='inner')
W = M[(M.sep_fwd <= 10)].copy()          # DB in the play's area at the throw
print('plays with a transition and DB within 10 yd of target at throw:', len(W), 'DBs', W.nfl_id.nunique())
def z(v): return (v - v.mean()) / v.std()
W['doe_z'] = z(W.doe)
out = []
for y, fam in [('sep_arr', 'ols'), ('closing', 'ols'), ('comp', 'logit'), ('expected_points_added', 'ols')]:
    f = f'{y} ~ doe_z + bs(sep_fwd, df=4) + pl + C(cov) + C(mz) + b_before_pf'
    m = (smf.ols(f, W).fit(cov_type='cluster', cov_kwds={'groups': W.nfl_id}) if fam == 'ols'
         else smf.logit(f, W).fit(disp=0, cov_type='cluster', cov_kwds={'groups': W.nfl_id}))
    ci = m.conf_int().loc['doe_z']; out.append(dict(level='play', outcome=y, n=int(m.nobs), coef_per_sd=m.params.doe_z, lo=ci[0], hi=ci[1], p=m.pvalues.doe_z))
# primary defender subset (closest cohort DB and <= 4 yd at arrival)
Pm = W[W.closest & (W.sep_arr <= 4)].copy(); Pm['doe_z'] = z(Pm.doe)
for y in ['comp', 'expected_points_added']:
    f = f'{y} ~ doe_z + bs(sep_fwd, df=3) + pl'
    m = smf.ols(f, Pm).fit(cov_type='cluster', cov_kwds={'groups': Pm.nfl_id})
    ci = m.conf_int().loc['doe_z']; out.append(dict(level='play/primary', outcome=y, n=int(m.nobs), coef_per_sd=m.params.doe_z, lo=ci[0], hi=ci[1], p=m.pvalues.doe_z))
# player level: closing over expected on all plays within 10 yd at throw (not just transition plays)
A = K[K.sep_fwd <= 10].copy()
A['sep_arr_oe'] = smf.ols('sep_arr ~ bs(sep_fwd, df=4) + pl', A).fit().resid
A['comp_oe'] = A.comp - smf.logit('comp ~ bs(sep_fwd, df=4) + pl', A).fit(disp=0).predict(A)
A['epa_oe'] = A.expected_points_added - smf.ols('expected_points_added ~ bs(sep_fwd, df=4) + pl', A).fit().predict(A)
PL = A.groupby('nfl_id').agg(sep_arr_oe=('sep_arr_oe', 'mean'), comp_oe=('comp_oe', 'mean'), epa_oe=('epa_oe', 'mean'), n_tg=('sep_arr_oe', 'size'))
TR = G.groupby('nfl_id').agg(doe=('doe', 'mean'), n_bp=('doe', 'size'))
X = PL.join(TR, how='inner').join(pl[['nfl_position']]); X = X[(X.n_tg >= 10) & (X.n_bp >= 30)]
X['safety'] = (X.nfl_position != 'CB').astype(float)
C = pd.read_parquet('analysis/agents/debate/A/a2_players.parquet')[['c_v05', 'sg_v05_z']]
X = X.join(C)
for y in ['sep_arr_oe', 'comp_oe', 'epa_oe']:
    for xv in ['doe', 'c_v05', 'sg_v05_z']:
        d = X[[y, xv, 'safety', 'n_tg']].dropna()
        m = sm.WLS(z(d[y]), sm.add_constant(pd.DataFrame({'x': z(d[xv]), 's': d.safety})), weights=d.n_tg).fit(cov_type='HC3')
        ci = m.conf_int().loc['x']; out.append(dict(level=f'player({xv})', outcome=y, n=len(d), coef_per_sd=m.params.x, lo=ci[0], hi=ci[1], p=m.pvalues.x))
# reliability of player catch-point closing
rng = np.random.default_rng(1); rs = []
grp = [d.sep_arr_oe.to_numpy() for _, d in A.groupby('nfl_id') if len(d) >= 10]
for _ in range(50):
    a, b = [], []
    for v in grp:
        i = rng.permutation(len(v)); h = len(v) // 2; a.append(v[i[:h]].mean()); b.append(v[i[h:]].mean())
    rs.append(np.corrcoef(a, b)[0, 1])
r = np.mean(rs); print('player sep_arr_oe split-half SB', round(2 * r / (1 + r), 3), 'n', len(grp))
O = pd.DataFrame(out); print(O.round(4).to_string(index=False)); O.to_csv('analysis/agents/debate/A/a4_outcomes.csv', index=False)
# base rates
print('base: completion', round(W.comp.mean(), 3), 'mean sep_arr', round(W.sep_arr.mean(), 2), 'mean closing', round(W.closing.mean(), 2))
# quartile illustration
W['q'] = pd.qcut(W.doe, 4, labels=['Q1 slow', 'Q2', 'Q3', 'Q4 fast'])
print(W.groupby('q', observed=True).agg(n=('comp', 'size'), sep_arr=('sep_arr', 'mean'), closing=('closing', 'mean'), comp=('comp', 'mean'), epa=('expected_points_added', 'mean'), sep_fwd=('sep_fwd', 'mean')).round(3))
