"""Verdict analysis #4: discriminant validity of Combine Drive (c_v05 = mean of BACK_PEDAL 45 and 90 drill speed 0.5 s
after the plant, raw z) -> game DRIVE+ (doe05 = player mean of v0.5 over expected), controls safety + weight, HC1 SE.
(a) add 3-cone, short shuttle, Combine drill top speed: each alone and all together, on the common n and on own n.
(b) placebos: Combine Drive -> game DB top speed, -> game backpedal speed (raw and over expected). Expect ~0.
Run from project root: .venv\\Scripts\\python.exe analysis\\final\\outcome\\o4_discriminant.py"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = 'analysis/final/outcome/'; A = 'analysis/agents/debate/A/'; D = 'data/nfl-big-data-bowl-2027/'
X = pd.read_parquet(A + 'a2_players.parquet')                     # 102 drafted DBs, >=30 game transitions
cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
X = X.join(cr[['three_cone', 'short_shuttle']])
# Combine drill top speed: max speed per BACK_PEDAL 45/90 attempt, averaged per player
DR = ['BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION', 'BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL']
c = pd.read_csv(D + 'combine_tracking.csv', usecols=['event_id', 'nfl_id', 'entity_type', 'drill_name', 's'])
c = c[c.drill_name.isin(DR) & (c.entity_type == 'PLAYER')]
top = c.groupby(['event_id', 'nfl_id', 'drill_name']).s.max().groupby('nfl_id').mean().rename('drill_top')
X = X.join(top)
cb = pd.read_parquet('analysis/agents/db/combine_bp_players.parquet')
X = X.join(cb[['c45_bp_speed', 'c90_bp_speed']].mean(axis=1).rename('drill_bp_speed'))   # Combine drill backpedal (pre-plant) speed
# game placebos
G = pd.read_parquet(A + 'a2_game_doe_plays.parquet')
G['bp_oe'] = smf.ols('b_speed ~ C(cov) + C(mz) + b_before_pf + bs(b_len, df=3) + C(season)', G).fit().resid
X = X.join(G.groupby('nfl_id').agg(game_bp_speed=('b_speed', 'mean'), game_bp_oe=('bp_oe', 'mean')))
gs = pd.read_parquet('data/game_speed.parquet'); gs = gs[gs.plays >= 10]
X = X.join(gs.groupby('nfl_id').agg(game_top_mean=('game_top', 'mean'), game_top_max=('game_top', 'max'), n_games_top=('game_top', 'size')))
X.to_csv(OUT + 'o4_players.csv')
print('n', len(X), X[['c_v05', 'doe05', 'three_cone', 'short_shuttle', 'drill_top', 'game_top_mean', 'game_bp_speed']].notna().sum().to_dict())
print('r(c_v05, drill_bp_speed)', round(X[['c_v05', 'drill_bp_speed']].corr().iloc[0, 1], 3)); print('r(c_v05, drill_top)', round(X[['c_v05', 'drill_top']].corr().iloc[0, 1], 3), 'r(c_v05, 3cone)', round(X[['c_v05', 'three_cone']].corr().iloc[0, 1], 3),
      'r(c_v05, shuttle)', round(X[['c_v05', 'short_shuttle']].corr().iloc[0, 1], 3))

def z(v): return (v - v.mean()) / v.std()
rows = []
def fit(y, ctrl, d, label, sample):
    d = d[['c_v05', y, 'safety', 'combine_weight', *ctrl]].dropna()
    Z = pd.DataFrame({'combine_drive': z(d.c_v05), 'safety': d.safety, 'weight': z(d.combine_weight)}, index=d.index)
    for k in ctrl: Z[k] = z(d[k])
    m = sm.OLS(z(d[y]), sm.add_constant(Z)).fit(cov_type='HC1'); ci = m.conf_int().loc['combine_drive']
    r = dict(analysis=label, sample=sample, outcome=y, extra_controls='+'.join(ctrl) or 'none', n=len(d),
             beta_sd=m.params.combine_drive, lo=ci[0], hi=ci[1], p=m.pvalues.combine_drive)
    for k in ctrl: r[f'beta_{k}'] = m.params[k]; r[f'p_{k}'] = m.pvalues[k]
    rows.append(r)
EX = ['three_cone', 'short_shuttle', 'drill_top']
common = X.dropna(subset=['c_v05', 'doe05', 'safety', 'combine_weight', *EX])
fit('doe05', [], X, 'primary', 'all')
fit('doe05', [], common, 'primary', 'common n (all 3 controls present)')
for k in EX:
    fit('doe05', [k], X, f'+ {k}', 'own n')
    fit('doe05', [k], common, f'+ {k}', 'common n')
fit('doe05', EX, common, '+ all three', 'common n')
# 3-cone/shuttle are often missing: drill top speed is available for nearly all, so also report the pairwise common n
for y, lab in [('game_top_mean', 'placebo: game top speed (mean of per-game max)'), ('game_top_max', 'placebo: game top speed (season max)'),
               ('game_bp_speed', 'placebo: game backpedal speed (raw)'), ('game_bp_oe', 'placebo: game backpedal speed (over expected)')]:
    fit(y, [], X, lab, 'all')
# follow-up (backpedal placebo is not null): does the transfer survive controlling backpedal speed, game or Combine?
fit('doe05', ['game_bp_speed'], X, '+ game backpedal speed', 'own n')
fit('doe05', ['drill_bp_speed'], X, '+ Combine drill backpedal speed', 'own n')
# Combine Drive (raw v0.5) is r~0.82 with the drill's own pre-plant backpedal speed: swap test
d = X.rename(columns={'c_v05': '_c', 'drill_bp_speed': 'c_v05'}); fit('doe05', [], d, 'SWAP: Combine drill backpedal speed alone (in place of Combine Drive)', 'all'); rows[-1]['note'] = 'beta is for drill backpedal speed'
fit('game_bp_speed', ['drill_bp_speed'], X, 'placebo: game backpedal speed (raw), + Combine drill backpedal speed', 'own n')
R = pd.DataFrame(rows); R.to_csv(OUT + 'o4_results.csv', index=False)
pd.set_option('display.width', 250); print(R.round(3).to_string(index=False))

# ---- forest figure ----
show = [('primary', 'all', 'doe05', 'Primary (all DBs)', 'p'),
        ('primary', 'common n (all 3 controls present)', 'doe05', 'Primary, common-n subsample', 'c'),
        ('+ three_cone', 'common n', 'doe05', '+ 3-cone', 'c'), ('+ short_shuttle', 'common n', 'doe05', '+ short shuttle', 'c'),
        ('+ drill_top', 'common n', 'doe05', '+ drill top speed', 'c'), ('+ all three', 'common n', 'doe05', '+ all three', 'c'),
        ('+ drill_top', 'own n', 'doe05', '+ drill top speed', 'c'),
        ('+ Combine drill backpedal speed', 'own n', 'doe05', '+ drill backpedal speed (r = 0.82)', 'c'),
        ('placebo: game top speed (mean of per-game max)', 'all', 'game_top_mean', 'Game top speed', 'x'),
        ('placebo: game backpedal speed (raw)', 'all', 'game_bp_speed', 'Game backpedal speed', 'x'),
        ('placebo: game backpedal speed (over expected)', 'all', 'game_bp_oe', 'Game backpedal speed, over exp.', 'x')]
COL = {'p': '#0072B2', 'c': '#009E73', 'x': '#D55E00'}
F = [(lab, k, R[(R.analysis == a) & (R['sample'] == s) & (R.outcome == y)].iloc[0]) for a, s, y, lab, k in show]
plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(15, 9))
for i, (lab, k, r) in enumerate(F[::-1]):
    ax.errorbar(r.beta_sd, i, xerr=[[r.beta_sd - r.lo], [r.hi - r.beta_sd]], fmt='o', ms=10, color=COL[k], elinewidth=2.5, capsize=5)
    ax.text(1.02, i, f'{r.beta_sd:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]  p {r.p:.3f}  n {r.n}', transform=ax.get_yaxis_transform(), va='center', fontsize=13, color=COL[k])
for y0, txt in [(len(F) - 0.5, 'Outcome: game DRIVE+'), (2.5, 'Placebo outcomes (expect ≈0)')]:
    ax.axhline(y0 if y0 < len(F) - 1 else len(F), color='#ccc', lw=0)
ax.axhline(2.5, color='#bbb', lw=1, ls=':')
ax.text(-0.55, 2.3, 'PLACEBO OUTCOMES (expect ≈0)', fontsize=12, color=COL['x'], transform=ax.get_yaxis_transform(), va='bottom', fontweight='bold')
ax.text(-0.45, len(F) - 0.45, 'OUTCOME: GAME DRIVE+', fontsize=12, color=COL['p'], transform=ax.get_yaxis_transform(), va='bottom', fontweight='bold')
ax.axvline(0, color='#555', lw=1.2); ax.set_xlim(-0.3, 1.3)
ax.set_yticks(range(len(F)), [l for l, _, _ in F[::-1]]); ax.set_xlabel('Standardized β of Combine Drive (SD per SD), HC1 95% CI')
pb = R[(R.analysis == 'placebo: game backpedal speed (raw)')].iloc[0]
ttl = ('Combine Drive survives agility and top-speed controls and misses game top speed,\nbut it also predicts game backpedal speed (placebo fails) and cannot be told apart\nfrom the drill\'s own backpedal speed' if pb.p < .05 else
       'Combine Drive tracks game DRIVE+, not agility, top speed or backpedal speed')
ax.set_title(ttl, fontsize=16, loc='left', pad=12)
fig.text(0.01, 0.01, 'All models control safety (vs CB) and Combine weight. Blue: primary. Green: + one extra control; "common n" rows use the 20 DBs with\n3-cone, shuttle and drill top speed, the other green rows all 102. Orange: Combine Drive predicting game outcomes it should not.', fontsize=11.5, color='#555')
fig.subplots_adjust(left=0.27, right=0.70, top=0.84, bottom=0.15); fig.savefig(OUT + 'fig_o4_discriminant_forest.png', dpi=150); print('saved fig')
