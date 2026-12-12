"""Draft figure: reliability (x) vs within-position, weight-controlled transfer r (y), one point per drill x measure."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

OUT = 'analysis/agents/audit/'
S = pd.read_csv(OUT + 'signal_map_full.csv')
S = S[S.transfer_r.notna() & S.reliability.notna()].copy()
S.loc[~S.drill.str.contains('SKILL|:') | S.drill.str.match(r'^(FORTY|SHORT|THREE)'), 'family'] = 'ALL'
COL = {'WR': '#257de0', 'TE': '#f47230', 'DB': '#00b894', 'DL': '#6a4ce2', 'OL': '#ec4647', 'ALL': '#4a4a4a'}
MK = {'WR': 'o', 'TE': 's', 'DB': '^', 'DL': 'D', 'OL': 'v', 'ALL': 'P'}
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e7e7e7'

fig, ax = plt.subplots(figsize=(9, 6.2), dpi=150)
ax.axhspan(-1, 1, xmin=0, xmax=1, color='white')
ax.axvline(0.4, color='#c2c2c2', lw=1); ax.axvline(0.7, color='#c2c2c2', lw=1, ls=':')
ax.axhline(0, color='#c2c2c2', lw=1)
for fam in COL:
    for src, filled in [('test-retest', True), ('cross-drill proxy', False)]:
        d = S[(S.family == fam) & (S.rel_source == src)]
        if d.empty:
            continue
        sig = d.transfer_lo > 0
        ax.errorbar(d.reliability, d.transfer_r, yerr=[d.transfer_r - d.transfer_lo, d.transfer_hi - d.transfer_r],
                    fmt='none', ecolor=COL[fam], alpha=0.18, lw=0.8, zorder=1)
        ax.scatter(d.reliability, d.transfer_r, s=46, marker=MK[fam], zorder=3, linewidths=1.4,
                   facecolors=COL[fam] if filled else 'white', edgecolors=COL[fam] if filled else COL[fam],
                   label=('40 / shuttle / 3-cone (all positions)' if fam == 'ALL' else f'{fam} drills') if src == 'test-retest' or fam not in S[S.rel_source == 'test-retest'].family.values else None)
for _, r in S[S['class'].str.startswith('trust') | (S.transfer_q < 0.1)].iterrows():
    ax.annotate(f"{r.drill.split(':')[1][:22].lower()} · {r.measure}", (r.reliability, r.transfer_r),
                xytext=(5, 4), textcoords='offset points', fontsize=7, color=INK)
lo_x = min(-0.1, S.reliability.min() - 0.05)
ax.set_xlim(lo_x, 1.0); ax.set_ylim(-0.6, 0.8)
kw = dict(fontsize=9, color=MUTED, fontweight='bold')
ax.text(0.98, 0.77, 'trust\n(reliability >= 0.4, transfer CI > 0)', ha='right', va='top', **kw)
ax.text(0.98, -0.57, "repeatable but\ndoesn't transfer", ha='right', va='bottom', **kw)
ax.text(0.38, 0.77, 'noise\n(reliability < 0.4)', ha='right', va='top', **kw)
ax.set_xlabel('Reliability of the player-level score\n(filled: test-retest ICC(2,1) stepped up to attempts taken; '
              'hollow: cross-drill proxy, a lower bound)', fontsize=8.5, color=INK)
ax.set_ylabel('Transfer: partial r with game analogue\n(within position group, controlling weight)', fontsize=8.5, color=INK)
ax.set_title('Combine tracking signal map: drill × measure (measures with a game analogue)', fontsize=11, color=INK, loc='left')
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
for sp in ['left', 'bottom']:
    ax.spines[sp].set_color('#c2c2c2')
ax.tick_params(colors=MUTED, labelsize=8)
ax.legend(frameon=False, fontsize=8, loc='lower left', ncol=3, bbox_to_anchor=(0, -0.36))
fig.text(0.01, 0.005, 'Bars: bootstrap 95% CI. Labelled: class trust, or transfer BH q < 0.1. Solid line x = 0.4, dotted x = 0.7.\n'
         'Game analogues: top speed (mean per-game max), p90 speed 0.5/1.0 s after snap, p90 peak accel (0-2 s), p90 peak decel.',
         fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT + 'signal_map.png')
print('saved', len(S), 'points')
