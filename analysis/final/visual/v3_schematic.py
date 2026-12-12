"""Measurement schematic: one real Combine 45-degree backpedal rep (Darrell Luter, 2023), break onset + plant detected with
the analysis/agents/db/combine_bp.py rules, and the speed trace with the 0.5 s drive window."""
import sys; sys.path.insert(0, 'analysis/final/visual')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from vis_common import *

style()
EV = sys.argv[1] if len(sys.argv) > 1 else '20250228100300_1740777037963_000'     # Trey Amos (CB), 45° rep with a visible plant dip
c = pd.read_csv(D + 'combine_tracking.csv')
d = c[(c.event_id == EV) & (c.entity_type == 'PLAYER')].sort_values('time')
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id'); who = pl.loc[int(d.nfl_id.iloc[0])]
m = combine_measure(d)
st, b, p = m['st'], m['b'], m['p']
X, Y = canon(m['x'], m['y'], p, m['h0'])
t = (np.arange(len(m['s'])) - p) / HZ
s = m['s']
end = min(p + 16, len(s))
pk = st + int(np.argmax(s[st:p + 1]))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw=dict(width_ratios=[1, 1.6]))
# --- path
c0 = max(st, p - 15)     # path panel: last 1.5 s of the drop, plant, first 1.0 s after
rng_ = slice(c0, end)
a1.plot(X[rng_], Y[rng_], color=LGREY, lw=6, zorder=1, solid_capstyle='round')
a1.plot(X[c0:p + 1], Y[c0:p + 1], 'o', color=BLUE, ms=7, zorder=3, label='Drop / backpedal (last 1.5 s before the plant)')
a1.annotate(f'drop continues ↑ ({np.hypot(X[st] - X[c0], Y[st] - Y[c0]):.0f} yd more)', (X[c0], Y[c0]), xytext=(12, -4), textcoords='offset points', fontsize=11, color=BLUE, va='top')
a1.plot(X[p:p + 6], Y[p:p + 6], 'o', color=VERM, ms=8, zorder=3, label='Drive window (plant → +0.5 s)')
a1.plot(X[p + 6:end], Y[p + 6:end], 'o', color=VERM, ms=5, alpha=0.35, zorder=3)
a1.plot(X[b], Y[b], 'D', mfc='white', mec=DGREY, mew=2.2, ms=13, zorder=4, label='Break onset (heading > 20° off backpedal line)')
a1.plot(X[p], Y[p], '*', color='black', ms=22, zorder=5, label='Plant (lowest acceleration before the break)')
a1.plot(X[p + 5], Y[p + 5], 'o', mfc='white', mec=VERM, mew=3, ms=14, zorder=5)
a1.annotate('v0.5 measured here', (X[p + 5], Y[p + 5]), xytext=(18, 4), textcoords='offset points', fontsize=12, color=VERM, va='center')
a1.set_aspect('equal'); a1.set_xlabel('yards (break side →)'); a1.set_ylabel('yards (backpedal ↓)')
a1.set_title('Path around the plant (10 Hz)', fontsize=15)
a1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=11, ncol=1)
xl = a1.get_xlim(); a1.set_xlim(min(xl[0], -3), max(xl[1], 7))
# --- speed
a2.axvspan(0, 0.5, color=VERM, alpha=0.14, lw=0)
a2.text(0.25, s[st:end].max() * 1.13, 'drive window\n0.5 s', ha='center', va='top', color=VERM, fontsize=12, fontweight='bold', bbox=dict(fc='white', ec='none', alpha=0.85), zorder=6)
tt, ss = t[max(st - 3, 0):end], s[max(st - 3, 0):end]
a2.plot(tt, ss, color=DGREY, lw=2.2, zorder=2)
a2.plot(t[c0:p + 1], s[c0:p + 1], 'o', color=BLUE, ms=5, zorder=3)
a2.plot(t[p:p + 6], s[p:p + 6], 'o', color=VERM, ms=7, zorder=3)
a2.axvline(0, color='black', lw=1.5, ls='-'); a2.axvline(t[b], color=DGREY, lw=1.5, ls='--')
a2.text(0.03, 0.4, 'plant', rotation=90, va='bottom', fontsize=12)
a2.text(t[b] + 0.03, 0.4, 'break onset', rotation=90, va='bottom', fontsize=12, color=DGREY)
a2.plot(t[p + 5], s[p + 5], 'o', mfc='white', mec=VERM, mew=3, ms=14, zorder=5)
a2.annotate(f'Combine Drive (v0.5) = {s[p + 5]:.2f} yd/s', (t[p + 5], s[p + 5]), xytext=(25, -45), textcoords='offset points',
            fontsize=13, color=VERM, fontweight='bold', arrowprops=dict(arrowstyle='-', color=VERM))
a2.annotate(f'peak backpedal speed {s[pk]:.2f} yd/s', (t[pk], s[pk]), xytext=(-30, 30), textcoords='offset points',
            fontsize=12, color=BLUE, ha='right', arrowprops=dict(arrowstyle='-', color=BLUE))
a2.set_xlabel('seconds relative to the plant'); a2.set_ylabel('speed (yd/s)')
a2.set_ylim(0, s[st:end].max() * 1.18); a2.set_xlim(tt[0], tt[-1] + 0.05)
a2.set_title('Speed trace: the drive window starts at the plant', fontsize=15)
fig.suptitle('Combine Drive: how fast a DB is moving 0.5 s after he plants out of the backpedal', x=0.01, ha='left', fontsize=19, fontweight='bold', y=0.985)
fig.text(0.01, 0.905, f'One real Combine rep: {who.display_name} ({who.nfl_position}), back-pedal & transition 45° drill, {who.draft_year}. The same plant rule and 0.5 s window, '
         'applied to every in-game backpedal→break,\nand adjusted for context, gives DRIVE+. Path rotated so the backpedal runs down and the break goes right.',
         fontsize=12, color=DGREY, va='top')
source(fig)
fig.tight_layout(rect=(0, 0.03, 1, 0.86)); fig.savefig(OUT + 'fig_measurement_schematic.png' if len(sys.argv) < 3 else sys.argv[2], dpi=150); plt.close(fig)
print(who.display_name, 'st b p', st, b, p, 'v_bp', round(s[pk], 2), 'v05', round(s[p + 5], 2))
