"""Step 2: pre-registered specificity test (see preregistration.md). Reads game_likeness.csv + signal_map_full.csv."""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

OUT = 'analysis/final/specificity/'
NP = 10_000
G = pd.read_csv(OUT + 'game_likeness.csv', index_col='drill')
S = pd.read_csv('analysis/agents/audit/signal_map_full.csv')
S = S[S.game_measure.notna() & S.transfer_r.notna()].copy()
S['z'] = np.arctanh(S.transfer_r)
S['w'] = S.n_transfer - 3
drills = sorted(S.drill.unique())
res = {}


def slope_single(d, gl):
    X = sm.add_constant(gl)
    return sm.WLS(d.z.to_numpy(), X, weights=d.w.to_numpy()).fit()


def primary(d, col='GL', tag='primary', weighted=True):
    d = d.copy(); d['gl'] = d.drill.map(G[col]).to_numpy()
    w = d.w.to_numpy() if weighted else np.ones(len(d))
    X = sm.add_constant(d.gl.to_numpy())
    f = sm.WLS(d.z.to_numpy(), X, weights=w).fit()
    b = f.params[1]
    rng = np.random.default_rng(2027)
    gl = d.gl.to_numpy(); bp = np.empty(NP)
    for i in range(NP):
        Xp = sm.add_constant(rng.permutation(gl))
        bp[i] = np.linalg.lstsq(Xp * np.sqrt(w)[:, None], d.z.to_numpy() * np.sqrt(w), rcond=None)[0][1]
    p = (1 + (np.abs(bp) >= abs(b)).sum()) / (NP + 1)
    rho, rp = spearmanr(d.gl, d.transfer_r)
    ci = f.conf_int()[1]
    res[tag] = dict(n_drills=len(d), slope=b, ci_lo=ci[0], ci_hi=ci[1], p_wls=f.pvalues[1], p_perm=p,
                    spearman_rho=rho, spearman_p=rp)


def secondary(d, col='GL', tag='secondary'):
    d = d.copy(); d['gl'] = d.drill.map(G[col]).to_numpy()
    M = pd.get_dummies(d.measure, dtype=float)
    w = d.w.to_numpy(); sw = np.sqrt(w); y = d.z.to_numpy()

    def fit_b(gl):
        X = np.column_stack([gl, M.to_numpy()])
        return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0][0]

    X = pd.concat([d[['gl']].reset_index(drop=True), M.reset_index(drop=True)], axis=1)
    f = sm.WLS(y, X, weights=w).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.drill)[0]})
    b = f.params['gl']; ci = f.conf_int().loc['gl']
    rng = np.random.default_rng(2027)
    glmap = G[col].reindex(drills).to_numpy()
    bp1 = np.empty(NP); bp2 = np.empty(NP)
    meas = d.measure.to_numpy(); dr = d.drill.to_numpy()
    for i in range(NP):
        m = dict(zip(drills, rng.permutation(glmap)))          # (i) shared shuffle
        bp1[i] = fit_b(np.array([m[x] for x in dr]))
        gl2 = np.empty(len(d))                                  # (ii) independent shuffle per measure
        for mm in np.unique(meas):
            k = meas == mm
            gl2[k] = rng.permutation(d.gl.to_numpy()[k])
        bp2[i] = fit_b(gl2)
    p1 = (1 + (np.abs(bp1) >= abs(b)).sum()) / (NP + 1)
    p2 = (1 + (np.abs(bp2) >= abs(b)).sum()) / (NP + 1)
    wm = d.groupby('measure').apply(lambda g: np.average(g.z, weights=g.w), include_groups=False)
    rho, rp = spearmanr(d.gl, d.z - d.measure.map(wm))
    res[tag] = dict(n_rows=len(d), n_drills=d.drill.nunique(), slope=b, ci_lo=ci.iloc[0], ci_hi=ci.iloc[1],
                    p_cluster=f.pvalues['gl'], p_perm_shared=p1, p_perm_indep=p2, spearman_rho=rho, spearman_p=rp)
    per = {}
    for mm, g in d.groupby('measure'):
        ff = sm.WLS(g.z.to_numpy(), sm.add_constant(g.gl.to_numpy()), weights=g.w.to_numpy()).fit()
        per[mm] = dict(slope=ff.params[1], p_wls=ff.pvalues[1], spearman=spearmanr(g.gl, g.transfer_r)[0])
    res[tag + '_per_measure'] = per


P = S[S.measure == 'peak_speed']
primary(P)
secondary(S)
primary(P[P.drill != 'FORTY_YARD_DASH:FORTY_YARD_DASH'], tag='sens_primary_no40')
secondary(S[S.drill != 'FORTY_YARD_DASH:FORTY_YARD_DASH'], tag='sens_secondary_no40')
primary(P, col='GL3', tag='sens_primary_GL3')
secondary(S, col='GL3', tag='sens_secondary_GL3')
primary(P, tag='sens_primary_OLS', weighted=False)
pr = res['primary']; se = res['secondary']
res['decision'] = dict(passes=bool(pr['slope'] > 0 and pr['p_perm'] < 0.05),
                       supported_across_measures=bool(se['slope'] > 0 and se['p_perm_shared'] < 0.05))
json.dump(res, open(OUT + 'results.json', 'w'), indent=2, default=float)
tab = P.assign(GL=P.drill.map(G.GL))[['drill', 'GL', 'n_transfer', 'transfer_r', 'transfer_lo', 'transfer_hi']]
tab.sort_values('GL').to_csv(OUT + 'peak_speed_rows.csv', index=False)
print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
