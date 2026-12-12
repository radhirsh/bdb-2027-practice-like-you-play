"""Sprint mechanical profile from the tracked 40: reliability, stopwatch agreement, and incremental validity for games.

Needs profile_attempts.parquet from fit_profile.py.  Run from project root:
    .venv\\Scripts\\python.exe analysis\\agents\\sprint\\analyze_profile.py
Every incremental test: outcome_z ~ C(grp) + forty_z + weight_z [+ controls] + param_z; z-scores within position
group; HC3 SEs plus a 2000-draw percentile bootstrap CI for the param coefficient; Holm across all incremental tests.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/agents/sprint/'
rng = np.random.default_rng(27)
PARAMS = ['vmax', 'tau', 'a0', 'prel', 'F0', 'Pmax']
GRP = {'WR': 'WR', 'TE': 'TE', 'CB': 'DB', 'FS': 'DB', 'SS': 'DB', 'DB': 'DB', 'DE': 'EDGE', 'OLB': 'EDGE',
       'DT': 'DL', 'NT': 'DL', 'T': 'OL', 'G': 'OL', 'C': 'OL', 'ILB': 'LB', 'MLB': 'LB'}
z = lambda v: (v - v.mean()) / v.std()

att = pd.read_parquet(OUT + 'profile_attempts.parquet')
att = att[att.qc].sort_values('attempt_time')
pl = pd.read_csv(D + 'players.csv'); cr = pd.read_csv(D + 'combine_results.csv')
cs = pd.read_csv(D + 'player_career_successes.csv')
P = pl.merge(cr.drop(columns='draft_year'), on='nfl_id').merge(cs, on='nfl_id').set_index('nfl_id')
P['grp'] = P.nfl_position.map(GRP)
P = P.join(att.groupby('nfl_id')[PARAMS + ['r2', 'rmse']].mean()).join(att.groupby('nfl_id').size().rename('n_att'))
out = []

# ---------------------------------------------------------------- 1. reliability across the two attempts
print('=== 1. Fit quality and reliability ===')
print(f'QC attempts {len(att)}, players {att.nfl_id.nunique()}, R2 median {att.r2.median():.4f}, '
      f'RMSE median {att.rmse.median():.3f} m/s (p95 {att.rmse.quantile(.95):.3f})')
two = att.groupby('nfl_id').filter(lambda d: len(d) >= 2).groupby('nfl_id').head(2)
two = two.assign(k=two.groupby('nfl_id').cumcount())
w = two.pivot(index='nfl_id', columns='k')
rel = []
for c in PARAMS + ['t0']:
    a, b = w[(c, 0)], w[(c, 1)]
    r = np.corrcoef(a, b)[0, 1]
    # within-group test-retest (removes position mean differences)
    g = P.grp.reindex(w.index)
    ra = a - a.groupby(g).transform('mean'); rb = b - b.groupby(g).transform('mean')
    rw = np.corrcoef(ra[g.notna()], rb[g.notna()])[0, 1]
    rel.append(dict(param=c, n_pairs=len(a), r_attempts=r, SB=2 * r / (1 + r), r_within_grp=rw, SB_within=2 * rw / (1 + rw)))
rel = pd.DataFrame(rel)
print(rel.round(3).to_string(index=False))
rel.to_csv(OUT + 'reliability.csv', index=False)

# ---------------------------------------------------------------- 2. agreement with stopwatch
print('\n=== 2. Correlation with stopwatch forty / ten_yd_split (player means) ===')
rows = []
for c in PARAMS:
    for sw in ['forty', 'ten_yd_split']:
        d = P[[c, sw, 'grp', 'combine_weight']].dropna()
        d = d[d.grp.notna()]
        r = np.corrcoef(d[c], d[sw])[0, 1]
        rw = np.corrcoef(d[c] - d.groupby('grp')[c].transform('mean'), d[sw] - d.groupby('grp')[sw].transform('mean'))[0, 1]
        rows.append(dict(param=c, stopwatch=sw, n=len(d), r_pooled=r, r_within_grp=rw))
sw = pd.DataFrame(rows)
print(sw.round(3).to_string(index=False))
sw.to_csv(OUT + 'stopwatch_corr.csv', index=False)
d = P[['forty', 'vmax', 'tau', 'grp']].dropna()
m = smf.ols('forty ~ C(grp) + vmax + tau', d).fit()
print(f'forty ~ grp + vmax + tau: R2={m.rsquared:.3f} (grp only {smf.ols("forty ~ C(grp)", d).fit().rsquared:.3f}), n={len(d)}')

# ---------------------------------------------------------------- 3. outcomes
gs = pd.read_parquet('data/game_speed_ratio.parquet')
gtop = gs.groupby('nfl_id').agg(g_top=('game_top', 'mean'), g_games=('game_top', 'size'))
P = P.join(gtop)
gr = pd.read_parquet('data/game_routes_feats.parquet')
gacc = gr.groupby('nfl_id').agg(g_v10=('g_v10', 'mean'), g_acc_peak=('g_acc_peak', 'mean'), g_routes=('g_v10', 'size'))
P = P.join(gacc)
pf = pd.read_parquet('data/players_features.parquet')[['soe', 'routes']]
P = P.join(pf)
ru = pd.read_parquet('data/rushers.parquet')[['getoff', 'pressure', 'rushes']]
P = P.join(ru)
ol = pd.read_parquet('data/oline.parquet')[['ppa_oe', 'pass_pro']]
P = P.join(ol)
P['pick'] = P.draft_overall_pick.fillna(300)
P['log_pick'] = np.log(P.pick)
P['seasons'] = 2026 - P.draft_year
P['scrim_snaps'] = P.career_offensive_snaps + P.career_defensive_snaps
P['snap_share'] = P.scrim_snaps / (P.seasons * 17 * 63)   # approx share of team scrimmage snaps available
P['log_gs'] = np.log1p(P.career_games_started)
P['log_snaps'] = np.log1p(P.scrim_snaps)
P.to_parquet(OUT + 'profile_players.parquet')

OUTCOMES = [  # name, column, filter, extra controls, family label
    ('game top speed (mean per game)', 'g_top', lambda d: d.g_games >= 5, '', 'a'),
    ('in-game speed 1.0 s after snap (WR/TE)', 'g_v10', lambda d: (d.g_routes >= 30) & d.grp.isin(['WR', 'TE']), '', 'a'),
    ('in-game peak accel first 1.5 s (WR/TE)', 'g_acc_peak', lambda d: (d.g_routes >= 30) & d.grp.isin(['WR', 'TE']), '', 'a'),
    ('WR/TE separation over expected', 'soe', lambda d: (d.routes >= 50) & d.grp.isin(['WR', 'TE']), '', 'b'),
    ('rusher get-off', 'getoff', lambda d: d.rushes >= 50, '', 'c'),
    ('rusher pressure rate', 'pressure', lambda d: d.rushes >= 50, '', 'c'),
    ('career games started (log1p)', 'log_gs', lambda d: d.grp.notna(), ' + log_pick + C(draft_year)', 'd'),
    ('snap share', 'snap_share', lambda d: d.grp.notna(), ' + log_pick + C(draft_year)', 'd'),
    ('OL pressure allowed over exp. (exploratory)', 'ppa_oe', lambda d: d.pass_pro >= 100, '', 'x'),
]


def boot_coef(d, formula, term, B=2000):
    y, X = None, None
    import patsy
    y, X = patsy.dmatrices(formula, d, return_type='dataframe')
    j = list(X.columns).index(term)
    Xv, yv = X.to_numpy(), y.to_numpy().ravel()
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(yv), len(yv))
        b, *_ = np.linalg.lstsq(Xv[i], yv[i], rcond=None)
        bs.append(b[j])
    return np.percentile(bs, [2.5, 97.5])


print('\n=== 3. Incremental validity beyond stopwatch forty + weight + position (+ pick, class for career) ===')
res = []
for name, col, flt, extra, fam in OUTCOMES:
    d = P[flt(P).fillna(False)].dropna(subset=[col, 'forty', 'combine_weight', 'grp'] + PARAMS).copy()
    if len(d) < 30:
        print('skip', name, len(d)); continue
    multi = d.grp.nunique() > 1
    for c in [col, 'forty', 'combine_weight'] + PARAMS:
        d[c + '_z'] = d.groupby('grp')[c].transform(z)
    d['y'] = z(d[col + '_z']) if True else d[col]
    base = 'y ~ forty_z + combine_weight_z' + (' + C(grp)' if multi else '') + extra
    m0 = smf.ols(base, d).fit(cov_type='HC3')
    mf = smf.ols('y ~ forty_z' + (' + C(grp)' if multi else ''), d).fit(cov_type='HC3')
    for p in PARAMS:
        m1 = smf.ols(base + f' + {p}_z', d).fit(cov_type='HC3')
        mb = smf.ols(f'y ~ {p}_z' + (' + C(grp)' if multi else ''), d).fit(cov_type='HC3')
        lo, hi = boot_coef(d, base + f' + {p}_z', f'{p}_z')
        ci = m1.conf_int().loc[f'{p}_z']
        res.append(dict(family=fam, outcome=name, param=p, n=len(d), groups=d.grp.nunique(),
                        b_alone=mb.params[f'{p}_z'], p_alone=mb.pvalues[f'{p}_z'],
                        b_forty_base=m0.params['forty_z'], b_forty_only=mf.params['forty_z'],
                        b=m1.params[f'{p}_z'], lo_hc3=ci[0], hi_hc3=ci[1], lo_boot=lo, hi_boot=hi,
                        p=m1.pvalues[f'{p}_z'], dR2=m1.rsquared - m0.rsquared, R2_base=m0.rsquared))
R = pd.DataFrame(res)
conf = R.family != 'x'
R.loc[conf, 'p_holm'] = multipletests(R.loc[conf, 'p'], method='holm')[1]
R.loc[~conf, 'p_holm'] = multipletests(R.loc[~conf, 'p'], method='holm')[1]
R.to_csv(OUT + 'incremental_results.csv', index=False)
pd.set_option('display.width', 250)
print(R[['outcome', 'param', 'n', 'b_alone', 'p_alone', 'b_forty_only', 'b', 'lo_hc3', 'hi_hc3', 'lo_boot', 'hi_boot',
         'p', 'p_holm', 'dR2']].round(3).to_string(index=False))
print(f'\nHolm family: {conf.sum()} tests (a-d); exploratory OL family separate ({(~conf).sum()} tests).')
print('Smallest raw p:', R.sort_values('p').head(5)[['outcome', 'param', 'b', 'p', 'p_holm']].round(4).to_string(index=False))
