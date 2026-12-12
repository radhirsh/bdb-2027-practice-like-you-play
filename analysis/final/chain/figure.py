"""Chain forest: Combine X -> game trait M (link 1) -> production (link 2) and indirect a*b, per position group.
Run after chain.py.  Output: analysis/final/chain/fig_chain_forest.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'analysis/final/chain/'
L1 = pd.read_csv(OUT + 'link1.csv'); L2 = pd.read_csv(OUT + 'link2.csv'); MED = pd.read_csv(OUT + 'mediation.csv')
SEN = pd.read_csv(OUT + 'sensitivity.csv')
RATE = {'WRTE': 'yprr', 'WR': 'yprr', 'RUSH': 'pressure_oe', 'DB': 'tackle_oe', 'OL': 'pa_oe'}
RATE_LBL = {'yprr': 'yds/route', 'pressure_oe': 'pressure OE', 'tackle_oe': 'tackles OE', 'pa_oe': 'pressure allowed OE'}
XL = {'forty_spd': '40 time (-)', 'ten_spd': '10-yd split (-)', 'c40_top': 'tracked 40 top speed', 'go': 'go-route peak speed',
      'gauntlet': 'gauntlet speed', 'c45_bp_speed': 'backpedal-45 speed', 'pr_v05': 'pass-rush drill start'}
ML = {'m_v10_route': 'route launch v1.0s', 'm_route_top': 'route top speed', 'm_route_med': 'route speed (median)',
      'm_v10_rush': 'rush launch v1.0s', 'm_getoff': 'get-off', 'm_v10_cov': 'coverage launch v1.0s',
      'm_bp_speed': 'game backpedal speed', 'm_v10_pp': 'pass-pro launch v1.0s'}
GL = {'WRTE': 'WR/TE', 'WR': 'WR', 'RUSH': 'EDGE/DL', 'DB': 'DB', 'OL': 'OL'}
BLUE, ORANGE, INK, INK2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'

rows = []   # (label, kind, data)
for g in ['WR', 'WRTE', 'RUSH', 'DB', 'OL']:
    rows.append((GL[g], 'head', None))
    for _, r in L1[L1.group == g].iterrows():
        y = RATE[g]
        b_rate = L2[(L2.group == g) & (L2.M == r.M) & (L2.Y == y)].iloc[0]
        b_snap = L2[(L2.group == g) & (L2.M == r.M) & (L2.Y == 'snap_share')].iloc[0]
        m_rate = MED[(MED.group == g) & (MED.X == r.X) & (MED.Y == y)].iloc[0]
        m_snap = MED[(MED.group == g) & (MED.X == r.X) & (MED.Y == 'snap_share')].iloc[0]
        rows.append((f'{XL[r.X]} → {ML[r.M]}', 'row', dict(a=(r.b, r.lo, r.hi, r.n), br=b_rate, bs=b_snap, mr=m_rate, ms=m_snap,
                                                                rate=RATE_LBL[y])))
        if g == 'WR' and r.X == 'go':
            sr = SEN[(SEN.label == 'route top | routes per game') & (SEN.Y == y)].iloc[0]
            ss = SEN[(SEN.label == 'route top | routes per game') & (SEN.Y == 'snap_share')].iloc[0]
            rows.append(('   same, adjusted for routes/game (exploratory)', 'sens', dict(a=(sr.a, sr.a_lo, sr.a_hi), br=sr, bs=ss)))

n = len(rows)
fig, axes = plt.subplots(1, 3, figsize=(13, 0.36 * n + 1.9), sharey=True, gridspec_kw=dict(wspace=0.06))
ys = np.arange(n)[::-1]
titles = ['Link 1: Combine → game trait', 'Link 2: game trait → production', 'Indirect: Combine → production (a×b)']
for ax, t in zip(axes, titles):
    ax.axvline(0, color=INK2, lw=1)
    ax.set_title(t, fontsize=10.5, color=INK, loc='left')
    ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(INK2); ax.tick_params(colors=INK2, labelsize=8.5)
    ax.set_xlabel('standardised coefficient (SD/SD), 95% CI', fontsize=8.5, color=INK2)


def pt(ax, y, b, lo, hi, c, mk, hollow=False):
    ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle='round')
    ax.plot(b, y, mk, ms=7, color=c, mfc='white' if hollow else c, mec=c, mew=1.6, zorder=3)


for y, (lbl, kind, d) in zip(ys, rows):
    if kind == 'head':
        for ax in axes: ax.axhspan(y - 0.5, y + 0.5, color='#f4f4f4', zorder=0)
        continue
    hol = kind == 'sens'
    a = d['a']
    sig1 = a[1] > 0 or a[2] < 0
    pt(axes[0], y, a[0], a[1], a[2], INK, 'D', hollow=hol or not sig1)
    br, bs = d['br'], d['bs']
    if hol:
        pt(axes[1], y + 0.15, br.b, br.b_lo, br.b_hi, BLUE, 'o', True)
        pt(axes[1], y - 0.15, bs.b, bs.b_lo, bs.b_hi, ORANGE, 's', True)
        continue
    pt(axes[1], y + 0.15, br.b, br.lo, br.hi, BLUE, 'o')
    pt(axes[1], y - 0.15, bs.b, bs.lo, bs.hi, ORANGE, 's')
    for b_, yy in [(br, y + 0.15), (bs, y - 0.15)]:
        if b_.p_holm < 0.05:
            axes[1].text(b_.hi + 0.03, yy, 'Holm', fontsize=7, color=INK2, va='center')
    mr, ms = d['mr'], d['ms']
    pt(axes[2], y + 0.15, mr.indirect, mr.ind_lo, mr.ind_hi, BLUE, 'o')
    pt(axes[2], y - 0.15, ms.indirect, ms.ind_lo, ms.ind_hi, ORANGE, 's')

axes[0].set_yticks(ys)
axes[0].set_yticklabels([r[0] for r in rows], fontsize=8.5)
for t, (lbl, kind, d) in zip(axes[0].get_yticklabels(), rows):
    if kind == 'head': t.set_fontweight('bold'); t.set_color(INK)
    elif kind == 'sens': t.set_color(INK2); t.set_fontstyle('italic')
    else: t.set_color(INK)
axes[0].tick_params(axis='y', length=0)
axes[2].set_xlim(-0.25, 0.4)
axes[0].set_ylim(-0.7, n - 0.3)
# rate outcome per group in the legend text
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='D', color=INK, lw=2, ms=6, label='link 1 (hollow = CI includes 0)'),
     Line2D([], [], marker='o', color=BLUE, lw=2, ms=6, label='per-opportunity rate: WR yds/route, EDGE/DL pressure OE, DB tackles OE, OL pressure allowed OE'),
     Line2D([], [], marker='s', color=ORANGE, lw=2, ms=6, label='career snap share (| draft pick)')]
fig.legend(handles=h, loc='lower left', ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.01, -0.005))
fig.suptitle('Movement chain by position: Combine matched measure → in-game movement trait → regular-season production',
             x=0.01, ha='left', fontsize=12, color=INK, y=0.995)
fig.text(0.01, 0.955, 'Controls: position + weight (+ log pick for snap share). Link 2 = trait → outcome on all players with both; '
         'indirect = bootstrap a×b (2000). "Holm" = survives Holm over 30 link-2 tests. Rookies 2023–25 only.',
         fontsize=8, color=INK2, ha='left')
fig.subplots_adjust(left=0.24, right=0.99, top=0.91, bottom=0.09)
fig.savefig(OUT + 'fig_chain_forest.png', dpi=170)
print('saved')
