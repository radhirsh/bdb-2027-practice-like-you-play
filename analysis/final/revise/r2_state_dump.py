"""Run the companion notebook's code (cells up to the PSOE section) and pickle the intermediate state for revision-2
analyses. Run from a scratch working directory so the notebook's figures/ output does not touch submission/.
Usage: python r2_state_dump.py <notebook.ipynb> <out.pkl>"""
import json, sys, pickle, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
nb = json.load(open(sys.argv[1], encoding='utf-8'))
g = {'__name__': '__main__'}
import builtins
plt.show = lambda *a, **k: plt.close('all')
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code': continue
    src = ''.join(c['source'])
    if 'animation.FuncAnimation' in src or src.startswith('HL = ['): continue
    src = src.replace('from IPython.display import display, Image', 'display = print\nImage = None')
    print(f'--- cell {i}', flush=True)
    exec(compile(src, f'cell{i}', 'exec'), g)
    plt.close('all')
keep = ['W', 'S', 'SS', 'G', 'RT', 'GO', 'A_wr', 'go_best', 'Q', 'BASE', 'PAIR', 'GEXP', 'raw_slope', 'prim', 'p_perm',
        'pr_lo', 'pr_hi', 'loco_obs', 'bl', 'FOREST', 'TRAP', 'ROLE', 'ROLE_R', 'SR', 'AV', 'OUTL', 'CH', 'CHR', 'PAIRS',
        'sd_go', 'TESTS', 'SMAP', 'GLT', 'PSR', 'SPEC', 'pp', 'gm', 'pl', 'cr', 'R75T', 'DBR', 'CLIP', 'tau2', 's2w', 'mod']
pickle.dump({k: g[k] for k in keep if k in g}, open(sys.argv[2], 'wb'))
print('dumped', [k for k in keep if k not in g])
