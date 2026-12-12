"""Verdict analysis #1: out-of-sample catch-point link.
For A's 663 targeted plays (DB had a backpedal->break transition, within 10 yd of the tracked target at the throw),
DRIVE+ = the DB's empirical-Bayes-shrunk mean of b_v05_doe (speed 0.5 s after the plant, over expected) computed from
his transitions in OTHER games only (leave-one-game-out). Outcomes: separation at arrival (primary), completion, EPA.
Run from project root: .venv\\Scripts\\python.exe analysis\\final\\outcome\\o1_loo_catchpoint.py"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = 'analysis/final/outcome/'; A = 'analysis/agents/debate/A/'; D = 'data/nfl-big-data-bowl-2027/'
rng = np.random.default_rng(2027)

# ---- rebuild A's 663-play sample exactly (a4_outcome.py) ----
K = pd.read_parquet(A + 'a3_catchpoint.parquet')
G = pd.read_parquet(A + 'a2_game_doe_plays.parquet')
K['comp'] = (K.pass_result == 'C').astype(float); K['pl'] = K.pass_length.fillna(K.pass_length.median())
W = K.merge(G[['game_id', 'play_id', 'nfl_id', 'doe', 'b_v05_doe', 'cov', 'mz', 'b_before_pf']], on=['game_id', 'play_id', 'nfl_id'])
W = W[W.sep_fwd <= 10].copy()
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'route_ran'], low_memory=False)
W = W.merge(pp.rename(columns={'nfl_id': 'rec'}), on=['game_id', 'play_id', 'rec'], how='left')
W['route'] = W.route_ran.fillna('NA'); rc = W.route.value_counts(); W.loc[W.route.isin(rc[rc < 15].index), 'route'] = 'OTHER'
print('sample plays', len(W), 'DBs', W.nfl_id.nunique(), 'games', W.game_id.nunique())

# ---- EB hyperparameters (method of moments on all DB transitions) ----
y = 'b_v05_doe'
S = G.groupby('nfl_id')[y].agg(['mean', 'var', 'size'])
sig2 = (G.groupby('nfl_id')[y].var(ddof=1) * (S['size'] - 1)).sum() / (S['size'] - 1).sum()   # pooled within-DB var
mu = G[y].mean()
tau2 = max(np.average((S['mean'] - mu) ** 2 - sig2 / S['size'], weights=S['size']), 1e-6)
print(f'EB: mu {mu:.4f} sigma2 {sig2:.4f} tau2 {tau2:.5f} (tau {np.sqrt(tau2):.3f} yd/s)')
# per (DB, game) sums -> leave-one-game-out
pg = G.groupby(['nfl_id', 'game_id'])[y].agg(['sum', 'size']).reset_index()
tot = pg.groupby('nfl_id')[['sum', 'size']].sum().rename(columns={'sum': 'S', 'size': 'N'})
pg = pg.join(tot, on='nfl_id'); pg['n_loo'] = pg.N - pg['size']; pg['m_loo'] = (pg.S - pg['sum']) / pg.n_loo.replace(0, np.nan)
pg['k'] = tau2 / (tau2 + sig2 / pg.n_loo.replace(0, np.nan))
pg['drive_loo'] = (mu + pg.k * (pg.m_loo - mu)).fillna(mu)
W = W.merge(pg[['nfl_id', 'game_id', 'drive_loo', 'n_loo']], on=['nfl_id', 'game_id'], how='left')
sd = W.drive_loo.std(); W['drive_z'] = (W.drive_loo - W.drive_loo.mean()) / sd
print('LOO DRIVE+ across plays: SD', round(sd, 4), 'yd/s; median other-game transitions', W.n_loo.median(), '; plays with n_loo==0:', (W.n_loo == 0).sum())
W.to_parquet(OUT + 'o1_sample.parquet')

# ---- Combine Drive (c_v05, 45+90 mean) ----
P = pd.read_parquet(A + 'a2_players.parquet')[['c_v05']]
P['comb_z'] = (P.c_v05 - P.c_v05.mean()) / P.c_v05.std()       # z among A's 102 DBs
W = W.join(P[['comb_z']], on='nfl_id')

def fit_mixed(f, d):
    # lbfgs/powell/cg hit a singular boundary on this design; bfgs then nelder-mead converge to the same REML optimum
    for meth in ('bfgs', 'nm'):
        m = smf.mixedlm(f, d, groups=d.nfl_id).fit(reml=True, method=meth, maxiter=5000)
        if m.converged: return m
    return m
CTRL = 'bs(sep_fwd, df=4) + pl + C(mz) + C(route)'
rows = []
def rec(test, model, outcome, m, x, d, note=''):
    ci = m.conf_int().loc[x]
    rows.append(dict(test=test, model=model, outcome=outcome, x=x, n_plays=int(len(d)), n_db=d.nfl_id.nunique(), n_games=d.game_id.nunique(),
                     coef=m.params[x], lo=ci[0], hi=ci[1], p=m.pvalues[x], note=note))
for x, lab in [('drive_z', 'LOO DRIVE+ (z)'), ('comb_z', 'Combine Drive (z)')]:
    d = W.dropna(subset=[x]).copy()
    for out in ['sep_arr', 'expected_points_added']:
        f = f'{out} ~ {x} + {CTRL}'
        try:
            mm = fit_mixed(f, d)
            rec(lab, 'MixedLM, DB random intercept', out, mm, x, d, f'REML bfgs; converged={mm.converged}; DB var {float(mm.cov_re.iloc[0, 0]):.3f}')
        except Exception as e: print('mixedlm failed', out, x, e)
        rec(lab, 'OLS, game-clustered SE', out, smf.ols(f, d).fit(cov_type='cluster', cov_kwds={'groups': d.game_id}), x, d)
        rec(lab, 'OLS, DB-clustered SE', out, smf.ols(f, d).fit(cov_type='cluster', cov_kwds={'groups': d.nfl_id}), x, d)
    # completion: logit, clustered (route merged to keep separation)
    f = f'comp ~ {x} + bs(sep_fwd, df=4) + pl + C(mz) + C(route)'
    for g, nm in [('game_id', 'game'), ('nfl_id', 'DB')]:
        try:
            m = smf.logit(f, d).fit(disp=0, method='bfgs', maxiter=2000, cov_type='cluster', cov_kwds={'groups': d[g]})  # newton stalls: OTHER route has 0 incompletions
            rec(lab, f'Logit (log-odds), {nm}-clustered SE', 'completion', m, x, d)
        except Exception as e:
            m = smf.ols(f, d).fit(cov_type='cluster', cov_kwds={'groups': d[g]})
            rec(lab, f'LPM, {nm}-clustered SE', 'completion', m, x, d, f'logit failed: {e}')
# sensitivity: DBs with >=30 other-game transitions; and adding the play's own DRIVE (doe) as a mediator check
d = W[W.n_loo >= 30].copy(); f = f'sep_arr ~ drive_z + {CTRL}'
rec('LOO DRIVE+ (z)', 'MixedLM, DB random intercept, n_loo>=30', 'sep_arr', fit_mixed(f, d), 'drive_z', d)
d = W.copy(); d['own_z'] = (d.b_v05_doe - d.b_v05_doe.mean()) / d.b_v05_doe.std()
m = smf.ols(f'sep_arr ~ own_z + {CTRL}', d).fit(cov_type='cluster', cov_kwds={'groups': d.game_id})
rec('Own-play v0.5 DOE (z), in-sample', 'OLS, game-clustered SE', 'sep_arr', m, 'own_z', d, 'not out-of-sample; reference only')
R = pd.DataFrame(rows); R.to_csv(OUT + 'o1_results.csv', index=False)
pd.set_option('display.width', 250); print(R.drop(columns='note').round(4).to_string(index=False))
print('per 0.1 yd/s of LOO DRIVE+ = coef *', round(0.1 / sd, 3))

# ---- figure: separation at arrival by LOO DRIVE+ quartile, DB-cluster bootstrap 95% CI ----
W['q'] = pd.qcut(W.drive_loo.rank(method='first'), 4, labels=['Q1\nslowest', 'Q2', 'Q3', 'Q4\nfastest'])
Q = []
for q, d in W.groupby('q', observed=True):
    ids = d.nfl_id.unique(); grp = {i: g.sep_arr.to_numpy() for i, g in d.groupby('nfl_id')}; bs = []
    for _ in range(4000):
        s = rng.choice(ids, len(ids)); v = np.concatenate([grp[i] for i in s]); bs.append(v.mean())
    Q.append(dict(quartile=q.replace('\n', ' '), n_plays=len(d), n_db=len(ids), drive_lo=d.drive_loo.min(), drive_hi=d.drive_loo.max(),
                  sep_arr=d.sep_arr.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), sep_fwd=d.sep_fwd.mean()))
Q = pd.DataFrame(Q); Q.to_csv(OUT + 'o1_quartiles.csv', index=False); print(Q.round(3).to_string(index=False))
prim = R[(R.test == 'LOO DRIVE+ (z)') & (R.outcome == 'sep_arr') & (R.model == 'MixedLM, DB random intercept')].iloc[0]
plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(10, 6.5))
xs = np.arange(4)
ax.errorbar(xs, Q.sep_arr, yerr=[Q.sep_arr - Q.lo, Q.hi - Q.sep_arr], fmt='o', ms=11, color='#0072B2', ecolor='#0072B2', elinewidth=2.5, capsize=7)
for i, r in Q.iterrows(): ax.annotate(f'{r.sep_arr:.1f} yd\n{r.n_plays} plays, {r.n_db} DBs', (i, r.hi), textcoords='offset points', xytext=(0, 8), ha='center', fontsize=12, color='#333')
ax.axhline(W.sep_arr.mean(), color='#999', ls='--', lw=1.5); ax.text(3.45, W.sep_arr.mean() + 0.04, f'all plays\n{W.sep_arr.mean():.1f} yd', va='bottom', fontsize=12, color='#666')
ax.set_ylim(Q.lo.min() - 0.2, Q.hi.max() + 0.55); ax.set_xticks(xs, Q.quartile.str.replace(' ', '\n')); ax.set_xlim(-0.5, 3.8)
ax.set_xlabel("DB's DRIVE+ from his other games (leave-one-game-out quartile)"); ax.set_ylabel('Separation at pass arrival (yd)')
verdict = 'does not predict' if prim.p >= 0.05 else 'predicts'
ax.set_title(f"Out-of-sample DRIVE+ {verdict} catch-point separation\nadjusted: {prim.coef:+.2f} yd per SD [{prim.lo:+.2f}, {prim.hi:+.2f}], p = {prim.p:.2f}, {prim.n_plays} plays",
             fontsize=15, loc='left', pad=14)
fig.text(0.01, 0.01, 'Points: raw means, 95% CI from DB-cluster bootstrap. Title estimate: mixed model controlling separation at throw,\nair yards, man/zone and route, DB random intercept. DRIVE+ is EB-shrunk from the DB\'s other games only.', fontsize=11, color='#555')
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT + 'fig_o1_sep_by_loo_drive_quartile.png', dpi=150); print('saved fig')
