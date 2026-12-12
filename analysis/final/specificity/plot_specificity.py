"""Figure: peak-speed -> game top-speed transfer r (95% bootstrap CI) vs pre-registered game-likeness."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'analysis/final/specificity/'
T = pd.read_csv(OUT + 'peak_speed_rows.csv')
R = json.load(open(OUT + 'results.json'))
SHORT = {
    'DB:BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL': 'DB pedal 90', 'DB:BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION': 'DB pedal 45',
    'DB:BOX_DRILL': 'DB box', 'DB:GAUNTLET_DRILL': 'DB gauntlet', 'DB:LINE_DRILL': 'DB line',
    'DB:TERYL_AUSTIN_DRILL_1': 'DB Austin 1', 'DB:TERYL_AUSTIN_DRILL_2': 'DB Austin 2', 'DB:W_DRILL': 'DB W',
    'DL:BACK_PEDAL_AND_REACT': 'DL pedal', 'DL:BODY_CONTROL_DRILL': 'DL body ctrl', 'DL:FOUR_BAG_AGILITY_DRILL': 'DL 4-bag',
    'DL:FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION': 'DL wave', 'DL:PASS_RUSH_DRILL': 'DL pass rush',
    'DL:RUN_AND_CLUB_DRILL': 'DL club', 'DL:RUN_THE_HOOP_DRILL': 'DL hoop', 'FORTY_YARD_DASH:FORTY_YARD_DASH': '40-yd dash',
    'OL:FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE': 'OL wave', 'OL:OL_PULL_DRILL_DEEP_SHORT_PULL_LEFT': 'OL deep pull',
    'OL:OL_PULL_DRILL_FOLD_BLOCK_RIGHT': 'OL fold', 'OL:OL_PULL_DRILL_LONG_PULL_RIGHT': 'OL long pull',
    'OL:PASS_PRO-MIRROR_DRILL': 'OL mirror', 'OL:PASS_RUSH_DROP': 'OL drop', 'OL:SCREEN_DRILL': 'OL screen',
    'SHORT_SHUTTLE:SHORT_SHUTTLE': 'shuttle', 'TE:FLAT_ROUTE_LEFT': 'TE flat', 'TE:GAUNTLET_DRILL': 'TE gauntlet',
    'TE:HOOK_ROUTE_RIGHT': 'TE hook', 'TE:IN_ROUTE_LEFT': 'TE in', 'TE:WHEEL_ROUTE_LEFT': 'TE wheel',
    'THREE_CONE_DRILL:THREE_CONE_DRILL': '3-cone', 'WR:COMEBACK_ROUTE_RIGHT': 'WR comeback', 'WR:CURL_ROUTE_RIGHT': 'WR curl',
    'WR:DAGGER_ROUTE_LEFT': 'WR dagger', 'WR:GAUNTLET_DRILL': 'WR gauntlet', 'WR:GO_ROUTE_RIGHT': 'WR go route',
    'WR:OVER_SHOULDER_ADJUST': 'WR over-shoulder', 'WR:POST_CORNER_ROUTE_LEFT': 'WR post-corner L',
    'WR:POST_CORNER_ROUTE_RIGHT': 'WR post-corner R', 'WR:RED_ZONE_FADE_RIGHT': 'WR fade', 'WR:SLANT_ROUTE_LEFT': 'WR slant',
    'WR:SLOT_SAIL_ROUTE_RIGHT': 'WR sail', 'WR:SLOT_STRIKE_ROUTE_LEFT': 'WR strike', 'WR:SPEED_OUT_ROUTE_LEFT': 'WR speed-out'}
BLUE, ORANGE, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
plt.rcParams.update({'font.size': 15, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(figsize=(15, 9.5), dpi=150)
x, y = T.GL.to_numpy(), T.transfer_r.to_numpy()
go = T.drill.eq('WR:GO_ROUTE_RIGHT').to_numpy()
ax.vlines(x, T.transfer_lo, T.transfer_hi, color='#c8c8c8', lw=1.5, zorder=1)
ax.axhline(0, color=INK2, lw=1, zorder=0)
# WLS fit, back-transformed from Fisher z
pr = R['primary']
from statsmodels.api import WLS, add_constant
f = WLS(np.arctanh(y), add_constant(x), weights=T.n_transfer - 3).fit()
xx = np.linspace(x.min() - .1, x.max() + .1, 100)
ax.plot(xx, np.tanh(f.params[0] + f.params[1] * xx), color=INK2, lw=2, ls='--', zorder=2,
        label='weighted fit (Fisher z, weights n−3)')
ax.scatter(x[~go], y[~go], s=70, color=BLUE, edgecolor='white', lw=1.5, zorder=3, label='Combine drill')
ax.scatter(x[go], y[go], s=230, marker='D', color=ORANGE, edgecolor=INK, lw=1.5, zorder=4, label='WR go route')
# simple label repulsion in display-normalised space
lx, ly = x.copy(), y.copy() + 0.025
sx, sy = np.ptp(x), np.ptp(y)
for _ in range(1500):
    for i in range(len(lx)):
        dx = (lx[i] - lx) / sx; dy = (ly[i] - ly) / sy * 2.2
        d = np.hypot(dx, dy); d[i] = 9
        m = d < 0.085
        if m.any():
            ly[i] += 0.003 * np.sign(dy[m] + 1e-9).sum()
            lx[i] += 0.0015 * sx * np.sign(dx[m] + 1e-9).sum()
for i, d in enumerate(T.drill):
    g = go[i]
    ax.annotate(SHORT[d], (x[i], y[i]), (lx[i], ly[i]), fontsize=15 if g else 10.5, color=INK,
                fontweight='bold' if g else 'normal', ha='center', va='bottom',
                arrowprops=dict(arrowstyle='-', color='#aaaaaa', lw=0.6, shrinkA=0, shrinkB=4))
ax.set_xlabel('Game-likeness of the drill (pre-registered: mean z of peak/own-40 peak and run-up distance)')
ax.set_ylabel('Transfer r: drill peak speed → game top speed\n(partial on position & weight; 95% bootstrap CI)')
ax.set_title('Pre-registered test passes for top speed: more game-like drills transfer more (not general across measures)\n'
             f'slope {pr["slope"]:.3f} Fisher-z per unit (95% CI {pr["ci_lo"]:.3f} to {pr["ci_hi"]:.3f}), '
             f'permutation p = {pr["p_perm"]:.4f}, Spearman ρ = {pr["spearman_rho"]:.2f}, 43 drills',
             fontsize=16, loc='left', color=INK)
se = R['secondary']
ax.text(0.99, 0.02, f'Pre-registered. The 40 is the reference for game-likeness; dropping it gives slope {R["sens_primary_no40"]["slope"]:.3f}, '
        f'p = {R["sens_primary_no40"]["p_perm"]:.4f}.\nNot general: across all 5 drill→game measures, the slope is {se["slope"]:.3f} with permutation p = {se["p_perm_shared"]:.2f} (fails).',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=11.5, color=INK2)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.grid(axis='y', color='#ececec'); ax.set_axisbelow(True)
ax.legend(loc='upper left', frameon=False, fontsize=12.5)
fig.tight_layout()
fig.savefig(OUT + 'specificity_test.png')
