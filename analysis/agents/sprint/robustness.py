"""Robustness checks for the two leading signals from analyze_profile.py (post hoc, so exploratory):
  A. game top speed ~ a0 beyond forty + weight + position
  B. rusher pressure rate ~ tau beyond forty + weight + position
plus the dimensionality of 'profile beyond the forty' (how many independent tests the 6 parameters really are).
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

OUT = 'analysis/agents/sprint/'
P = pd.read_parquet(OUT + 'profile_players.parquet')
gs = pd.read_parquet('data/game_speed_ratio.parquet')
z = lambda v: (v - v.mean()) / v.std()
PARAMS = ['vmax', 'tau', 'a0', 'prel', 'F0', 'Pmax']

# ---- dimensionality: residualise each param on forty + weight within group, correlate residuals
d = P.dropna(subset=PARAMS + ['forty', 'combine_weight', 'grp']).copy()
for c in PARAMS + ['forty', 'combine_weight']:
    d[c + '_z'] = d.groupby('grp')[c].transform(z)
resid = pd.DataFrame({p: smf.ols(f'{p}_z ~ forty_z + combine_weight_z + C(grp)', d).fit().resid for p in PARAMS})
print(f'Correlation of parameter residuals after forty+weight+grp (n={len(d)}):')
print(resid.corr().round(2).to_string())
print('share of variance left after forty+weight+grp:', {p: round(resid[p].var() / d[p + '_z'].var(), 2) for p in PARAMS})

# attempt-level reliability of the 'shape' dimension: a0 residualised on vmax within group, attempt 1 vs 2
att = pd.read_parquet(OUT + 'profile_attempts.parquet')
att = att[att.qc].sort_values('attempt_time').join(P[['grp']], on='nfl_id').dropna(subset=['grp'])
att['shape'] = smf.ols('np.log(a0) ~ np.log(vmax) * C(grp)', att).fit().resid
two = att.groupby('nfl_id').filter(lambda x: len(x) >= 2).groupby('nfl_id').head(2)
two = two.assign(k=two.groupby('nfl_id').cumcount()).pivot(index='nfl_id', columns='k', values='shape')
r = two.corr().iloc[0, 1]
print(f'\nShape (log a0 | log vmax, grp) attempt test-retest r={r:.3f}, Spearman-Brown={2 * r / (1 + r):.3f}, n={len(two)}')


def fit(dd, f, term):
    m = smf.ols(f, dd).fit(cov_type='HC3')
    ci = m.conf_int().loc[term]
    return f'b={m.params[term]:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={m.pvalues[term]:.4f} n={int(m.nobs)}'


def prep(dd, cols):
    dd = dd.dropna(subset=cols + ['grp']).copy()
    for c in cols:
        dd[c + '_z'] = dd.groupby('grp')[c].transform(z)
    return dd


# ---- A. game top speed and a0
print('\n=== A. game top speed ~ a0 | forty, weight, grp ===')
gp = gs.groupby('nfl_id').agg(plays_pg=('plays', 'mean'))
r1 = gs[gs.year == 1].groupby('nfl_id').agg(g_top_r=('game_top', 'mean'), n_r=('game_top', 'size'))
g90 = gs.groupby('nfl_id').agg(g_p90=('p90', 'mean'))
A = P.join(gp).join(r1).join(g90)
A = A[A.g_games >= 5]
cols = ['g_top', 'forty', 'combine_weight', 'a0', 'tau', 'plays_pg']
a = prep(A, cols)
base = 'g_top_z ~ forty_z + combine_weight_z + C(grp)'
print('main          ', fit(a, base + ' + a0_z', 'a0_z'))
print('+ plays/game  ', fit(a, base + ' + np.log(plays_pg) + a0_z', 'a0_z'))
print('+ log pick    ', fit(a.assign(lp=np.log(a.pick)), base + ' + lp + a0_z', 'a0_z'))
print('tau instead   ', fit(a, base + ' + tau_z', 'tau_z'))
ar = prep(A[A.n_r >= 5], ['g_top_r', 'forty', 'combine_weight', 'a0'])
print('rookie season ', fit(ar, 'g_top_r_z ~ forty_z + combine_weight_z + C(grp) + a0_z', 'a0_z'))
ap = prep(A, ['g_p90', 'forty', 'combine_weight', 'a0'])
print('p90 play top  ', fit(ap, 'g_p90_z ~ forty_z + combine_weight_z + C(grp) + a0_z', 'a0_z'))
for g, dd in a.groupby('grp'):
    if len(dd) >= 25:
        print(f'  {g:5s}', fit(dd, 'g_top_z ~ forty_z + combine_weight_z + a0_z', 'a0_z'))
# rank-based partial correlation
rx = smf.ols('a0_z ~ forty_z + combine_weight_z + C(grp)', a).fit().resid
ry = smf.ols('g_top_z ~ forty_z + combine_weight_z + C(grp)', a).fit().resid
print('  Spearman partial r = %.3f (p=%.4f)' % stats.spearmanr(rx, ry))
a['a0_resid'] = rx; a['gtop_resid'] = ry
a.to_parquet(OUT + 'fig_gtop.parquet')

# ---- B. rusher pressure rate and tau
print('\n=== B. rusher pressure ~ tau | forty, weight, grp ===')
B = P[P.rushes >= 50]
b = prep(B, ['pressure', 'forty', 'combine_weight', 'tau', 'a0', 'getoff'])
base = 'pressure_z ~ forty_z + combine_weight_z + C(grp)'
print('main          ', fit(b, base + ' + tau_z', 'tau_z'))
print('+ log pick    ', fit(b.assign(lp=np.log(b.pick)), base + ' + lp + tau_z', 'tau_z'))
print('+ getoff      ', fit(b, base + ' + getoff_z + tau_z', 'tau_z'))
print('rushes>=150   ', fit(prep(P[P.rushes >= 150], ['pressure', 'forty', 'combine_weight', 'tau']), base + ' + tau_z', 'tau_z'))
print('WLS by rushes ', end='')
m = smf.wls(base + ' + tau_z', b, weights=b.rushes).fit(cov_type='HC3')
print(f"b={m.params['tau_z']:+.3f} p={m.pvalues['tau_z']:.4f}")
for g, dd in b.groupby('grp'):
    print(f'  {g:5s}', fit(dd, 'pressure_z ~ forty_z + combine_weight_z + tau_z', 'tau_z'))
rx = smf.ols('tau_z ~ forty_z + combine_weight_z + C(grp)', b).fit().resid
ry = smf.ols('pressure_z ~ forty_z + combine_weight_z + C(grp)', b).fit().resid
print('  Spearman partial r = %.3f (p=%.4f)' % stats.spearmanr(rx, ry))
infl = smf.ols(base + ' + tau_z', b).fit().get_influence().cooks_distance[0]
keep = infl < 4 / len(b)
print('drop Cook>4/n ', fit(b[keep], base + ' + tau_z', 'tau_z'), f'(dropped {(~keep).sum()})')
b['tau_resid'] = rx; b['press_resid'] = ry
b.to_parquet(OUT + 'fig_press.parquet')
