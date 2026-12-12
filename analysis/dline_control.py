import numpy as np, pandas as pd, statsmodels.formula.api as smf
X = pd.read_parquet('data/rushers.parquet')
S = X[X.rushes >= 50].copy()
S['edge'] = S.nfl_position.isin(['DE', 'OLB']).astype(int)
z = lambda v: (v - v.mean()) / v.std()
for c in ['dl_acc1_z', 'dl_v10_z', 'pr_v03', 'f40_acc1', 'f40_v10', 'f40_top', 'ten_yd_split', 'forty', 'broad_jump', 'vertical', 'combine_weight']:
    S[c + 'Z'] = z(S[c])
print(S.groupby('nfl_position')[['combine_weight', 'getoff', 'pressure', 'dl_acc1_z', 'rushes']].mean().round(3))
print('missing by test among', len(S), 'rushers:', {c: int(S[c].isna().sum()) for c in ['dl_acc1_z', 'forty', 'ten_yd_split', 'three_cone', 'short_shuttle', 'vertical', 'broad_jump', 'f40_acc1']})
for y in ['getoff', 'pressure', 'quick']:
    print('\n==', y)
    for f in ['C(nfl_position) + combine_weightZ',
              'dl_acc1_zZ + C(nfl_position) + combine_weightZ',
              'dl_v10_zZ + C(nfl_position) + combine_weightZ',
              'forty + C(nfl_position) + combine_weightZ',
              'ten_yd_split + C(nfl_position) + combine_weightZ',
              'broad_jumpZ + C(nfl_position) + combine_weightZ',
              'f40_acc1Z + C(nfl_position) + combine_weightZ',
              'dl_acc1_zZ + ten_yd_split + C(nfl_position) + combine_weightZ',
              'dl_acc1_zZ + broad_jumpZ + C(nfl_position) + combine_weightZ']:
        m = smf.wls(f'{y} ~ ' + f, data=S, weights=np.sqrt(S.rushes)).fit(cov_type='HC3')
        k = f.split(' + ')[0]
        extra = '' if k.startswith('C(') else f'  b={m.params[k]:+.4f} p={m.pvalues[k]:.4f}'
        print(f'  {f:62s} R2={m.rsquared:.3f} n={int(m.nobs)}{extra}')
