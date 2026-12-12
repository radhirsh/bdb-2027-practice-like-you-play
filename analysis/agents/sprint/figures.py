"""Draft figures: (1) rusher pressure vs tau beyond the forty (partial residuals); (2) tau coefficient across outcomes."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'analysis/agents/sprint/'
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})

# ---- Figure 1
b = pd.read_parquet(OUT + 'fig_press.parquet')
fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=200)
for g, col, mk in [('DL', BLUE, 'o'), ('EDGE', ORANGE, '^')]:
    d = b[b.grp == g]
    ax.scatter(d.tau_resid, d.press_resid, s=30, c=col, marker=mk, edgecolors='white', linewidths=0.8,
               label=f'{"Interior DL" if g == "DL" else "Edge"} (n={len(d)})', zorder=3)
k, c0 = np.polyfit(b.tau_resid, b.press_resid, 1)
xs = np.linspace(b.tau_resid.min(), b.tau_resid.max(), 50)
ax.plot(xs, c0 + k * xs, color=INK, lw=2, zorder=4)
ax.axhline(0, color=GRID, lw=1, zorder=1); ax.axvline(0, color=GRID, lw=1, zorder=1)
ax.set_xlabel('Sprint time constant τ, residual after forty + weight + group (SD)\n← quicker acceleration     slower acceleration →')
ax.set_ylabel('Pressure rate, residual (SD)')
ax.set_title('Rusher pressure rate vs 40-yard τ, beyond the stopwatch forty', fontsize=10, color=INK, loc='left')
ax.text(0.99, 0.97, 'β = −0.33 SD per SD τ, HC3 95% CI [−0.54, −0.12]\np = 0.002 raw, 0.095 Holm (48 tests), n = 80',
        transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK2,
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='none', alpha=0.9), zorder=5)
ax.text(0.0, -0.27, 'Exploratory: rushers with ≥50 pass rushes; post hoc robustness in robustness_output.txt.',
        transform=ax.transAxes, fontsize=7, color=INK2)
ax.legend(frameon=False, loc='lower left', fontsize=8)
fig.tight_layout(); fig.savefig(OUT + 'fig1_pressure_tau.png'); plt.close(fig)

# ---- Figure 2
R = pd.read_csv(OUT + 'incremental_results.csv')
R = R[R.param == 'tau'].iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=200)
ax.axvline(0, color=INK2, lw=1)
for i, r in R.iterrows():
    col = BLUE if r.family != 'x' else INK2
    ax.plot([r.lo_hc3, r.hi_hc3], [i, i], color=col, lw=2, solid_capstyle='round')
    ax.scatter(r.b, i, s=40, color=col, edgecolors='white', linewidths=1, zorder=3)
    ax.text(1.03, i, f'n={r.n}  p={r.p:.3f}  Holm={r.p_holm:.2f}', va='center', fontsize=7, color=INK2,
            transform=ax.get_yaxis_transform(), clip_on=False)
ax.set_yticks(range(len(R))); ax.set_yticklabels(R.outcome, fontsize=8)
ax.set_xlim(-0.6, 0.45)
ax.set_xlabel('Coefficient on τ (SD outcome per SD τ), controlling forty + weight + group\n(career outcomes also control log pick + draft class); bars = HC3 95% CI')
ax.set_title('Coefficient on 40-yard τ beyond the stopwatch forty, by outcome', fontsize=10, color=INK, loc='left')
ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.subplots_adjust(right=0.74); fig.savefig(OUT + 'fig2_tau_forest.png'); plt.close(fig)
print('saved')

