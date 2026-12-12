"""Revision 2, layout fixes after the first execution: Fig 3 title/footer width, animation subtitle and yard labels."""
import json
NB = 'submission/notebook.ipynb'
nb = json.load(open(NB, encoding='utf-8')); cells = nb['cells']
src = lambda c: ''.join(c['source'])
def rep(old, new):
    h = [c for c in cells if old in src(c)]; assert len(h) == 1, old[:60]
    h[0]['source'] = src(h[0]).replace(old, new).splitlines(keepends=True)
rep("""f'slope {pr_["slope"]:+.3f} (Fisher-z of partial r per SD of game-likeness), permutation p {pr_["p_perm"]:.4f}, '
             f'{pr_["n_drills"]} drills', loc='left', fontsize=14)""",
    """f'slope {pr_["slope"]:+.3f} per SD of game-likeness (Fisher-z units), permutation p {pr_["p_perm"]:.4f}, '
             f'{pr_["n_drills"]} drills', loc='left', fontsize=13.5)""")
rep("""f'{SPEC["post hoc: without the go route and the forty"]["p_perm"]:.3f}; run-up component alone p '
          f'{SPEC["post hoc: (b) run-up only"]["p_perm"]:.4f}\\npre-registered after the signal map; bars = 95% bootstrap CI; '
          'regular-season games')""",
    """f'{SPEC["post hoc: without the go route and the forty"]["p_perm"]:.3f};\\nrun-up component alone p '
          f'{SPEC["post hoc: (b) run-up only"]["p_perm"]:.4f}; pre-registered after the signal map; bars = 95% bootstrap CI; '
          'regular-season games')""")
rep("fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, 'fig3_specificity.png')",
    "fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'fig3_specificity.png')")
rep("ax_.text(yl, 12.2, f'{yl} yd', ha='center', va='top'", "ax_.text(yl, 0, f'{yl} yd', ha='center', va='center'")
rep("""fig.text(0.01, 0.865, 'Hollow ghost = the same path at the speed his forty and weight predict (Combine: go-route peak; '
         'NFL: season game speed). Labels: peak speed so far (yd/s).'""",
    """fig.text(0.01, 0.865, 'Hollow ghost = same path at the speed his forty + weight predict. Labels: peak speed so far (yd/s).'""")
json.dump(nb, open(NB, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('ok')
