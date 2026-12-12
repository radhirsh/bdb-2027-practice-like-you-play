"""Second revision pass: keep the original row order for frozen-model random streams; layout fixes (fig2, fig4, fig6, anim)."""
import json, re
NB = 'submission/notebook.ipynb'
nb = json.load(open(NB, encoding='utf-8')); cells = nb['cells']
src = lambda c: ''.join(c['source'])
def find(m):
    h = [i for i, c in enumerate(cells) if m in src(c)]; assert len(h) == 1, (m, h); return h[0]
def rep(i, old, new, count=1):
    s = src(cells[i]); assert s.count(old) == count, (i, old[:70], s.count(old))
    cells[i]['source'] = s.replace(old, new).splitlines(keepends=True)

i = find("W = W.sort_index()")
rep(i, "W = W.sort_index()                                            # fixed row order (permutation streams)\n", "")
i = find('# ROLE AND FOOTBALL-UNIT CHECKS')
s = src(cells[i])
head, body = s.split('\nfmt2 = ', 1)
body = re.sub(r'\bS\b', 'SS', body)
s = head + '\nSS = S.sort_index()   # fixed row order for the permutation streams in this cell (matches r1_revise.py)\nfmt2 = ' + body
cells[i]['source'] = s.splitlines(keepends=True)

i = find('# Figure 4: added-variable plot')
rep(i, "fig.subplots_adjust(left=0.12, right=0.97, top=0.84, bottom=0.17)", "fig.subplots_adjust(left=0.12, right=0.97, top=0.84, bottom=0.22)")
rep(i, """ax.text(xs_[-1], np.polyval(sl, xs_[-1]) + 0.06, f'+{sl[0]:.2f} yd/s game speed\\nper +1 yd/s go-route speed', ha='right',
        va='bottom', fontsize=11.5)""",
    """ax.text(0.98, 0.04, f'Black line: +{sl[0]:.2f} yd/s game speed\\nper +1 yd/s go-route speed', ha='right', va='bottom',
        fontsize=11.5, transform=ax.transAxes)
ax.set_ylim(ry.min() - 0.12, 1.0)""")
rep(i, "for pid, col, off in zip(ANIM_PAIR, (BLUE, ORANGE), ((-0.05, 0.55), (-0.35, 0.62))):",
       "for pid, col, off in zip(ANIM_PAIR, (BLUE, ORANGE), ((0.02, 0.42), (0.1, 0.62))):")
rep(i, """            (0.02, 0.03), xycoords='axes fraction', fontsize=10.5, color=DGREY, va='bottom')""",
       """            (0.01, 0.075), xycoords='figure fraction', fontsize=10.5, color=DGREY, va='bottom')""")

i = find('# Figure 2: the signal map')
rep(i, "fig.subplots_adjust(left=0.17, right=0.97, top=0.85, bottom=0.17)", "fig.subplots_adjust(left=0.17, right=0.97, top=0.80, bottom=0.15)")
rep(i, "          loc='lower right', fontsize=11, frameon=True, framealpha=.95, edgecolor='white')",
       "          loc='upper left', bbox_to_anchor=(0.01, 0.885), bbox_transform=fig.transFigure, ncol=3, fontsize=10.5,\n"
       "          frameon=False, handletextpad=0.2, columnspacing=1.0)")
rep(i, "ax.legend(handles=", "fig.legend(handles=")

i = find('# Figure 6: DB panel')
rep(i, "weight. Combine Drive '\n          'averages", "weight.\\nCombine Drive '\n          'averages")
rep(i, "fig.tight_layout(rect=(0, 0.04, 1, 0.95))", "fig.tight_layout(rect=(0, 0.07, 1, 0.95))")

i = find('T_C = 56')
rep(i, "lab.set_position((d_[fc], lane + 0.42)); lab.set_text(f'peak {s_[:fc + 1].max():.1f} yd/s')",
       "lab.set_position((d_[fc], lane + 0.42)); lab.set_ha('left' if d_[fc] < xmax / 2 else 'right')\n"
       "        lab.set_text(f'peak {s_[:fc + 1].max():.1f} yd/s')")
rep(i, "axg.set_title('NFL regular season: one dot per game; dashed = forty + weight prediction; bar = season mean', loc='left',\n              fontsize=13)",
       "axg.set_title('Regular season: one dot per game; dashed = forty + weight prediction', loc='left', fontsize=13)")
json.dump(nb, open(NB, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('ok')
