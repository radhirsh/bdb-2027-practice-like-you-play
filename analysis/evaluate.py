"""Reliability, Combine-to-game translation and separation links for the pre-specified features."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

rng = np.random.default_rng(11)
P = pd.read_parquet('data/players_wr_te.parquet')
f40 = pd.read_parquet('data/combine_forty.parquet')
stp = pd.read_parquet('data/combine_stops.parquet')
gr = pd.read_parquet('data/game_routes_feats.parquet')


def split_half(df, col, min_n):
    a, b = [], []
    for _, d in df.dropna(subset=[col]).groupby('nfl_id'):
        if len(d) < min_n:
            continue
        i = rng.permutation(len(d)); h = len(d) // 2
        a.append(d[col].iloc[i[:h]].mean()); b.append(d[col].iloc[i[h:]].mean())
    r = np.corrcoef(a, b)[0, 1]
    return round(2 * r / (1 + r), 2), len(a)


C40 = ['v05', 'v10', 'v15', 'acc_peak', 'top', 't_top', 't90', 'fade']
CST = ['peak_decel_z', 'stop_dist_z', 'stop_time_z', 'stop_dist_norm_z']
print('Combine reliability (Spearman-Brown split-half, players with 2+ attempts):')
for c in C40:
    print(f'  {c:18s}', split_half(f40, c, 2))
for c in CST:
    print(f'  {c:18s}', split_half(stp, c, 2))
G = ['g_v05', 'g_v10', 'g_v15', 'g_acc_peak', 'g_peak_decel', 'g_stop_dist', 'g_stop_dist_norm', 'g_stop_time']
print('Game reliability (players with 30+ routes / 15+ hitches):')
for c in G:
    print(f'  {c:18s}', split_half(gr, c, 15 if 'stop' in c or 'decel' in c else 30))

cp = f40.groupby('nfl_id')[C40].mean().join(stp.groupby('nfl_id')[CST].mean(), how='outer')
gp = gr.groupby('nfl_id')[G].mean().join(gr.groupby('nfl_id').size().rename('n_routes'))
gp = gp.join(gr[gr.g_peak_decel.notna()].groupby('nfl_id').size().rename('n_hitch'))
X = P.set_index('nfl_id').join(cp.add_prefix('c_')).join(gp)
X.to_parquet('data/players_features.parquet')
S = X[X.routes >= 40]


def boot(x, y, ctrl=None, n=3000):
    cols = [x, y] + ([ctrl] if ctrl else [])
    d = S[cols].dropna()
    if ctrl:  # partial correlation: residualise both on the control
        rx = sm.OLS(d[x], sm.add_constant(d[ctrl])).fit().resid
        ry = sm.OLS(d[y], sm.add_constant(d[ctrl])).fit().resid
    else:
        rx, ry = d[x], d[y]
    rx, ry = rx.to_numpy(), ry.to_numpy()
    r = np.corrcoef(rx, ry)[0, 1]
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(rx), len(rx))
        bs.append(np.corrcoef(rx[i], ry[i])[0, 1])
    p = 2 * min((np.array(bs) <= 0).mean(), (np.array(bs) >= 0).mean())
    return r, np.percentile(bs, [2.5, 97.5]), max(p, 1 / n), len(d)


rows = []
for c in ['c_' + k for k in C40 + CST] + ['forty', 'ten_yd_split', 'three_cone', 'short_shuttle', 'vertical',
                                           'broad_jump', 'ngs_athleticism_score', 'pick']:
    r, ci, p, n = boot(c, 'soe')
    rp, cip, pp_, n2 = boot(c, 'soe', 'forty') if c != 'forty' else (np.nan, [np.nan] * 2, np.nan, n)
    rows.append(dict(feature=c, r=r, lo=ci[0], hi=ci[1], p=p, n=n, r_given_40=rp, lo40=cip[0], hi40=cip[1], p40=pp_))
T = pd.DataFrame(rows)
T['p_holm'] = multipletests(T.p, method='holm')[1]
print('\nSeparation over expected vs Combine features (players with 40+ routes):')
print(T.round(3).to_string(index=False))

print('\nTranslation: Combine feature -> same feature in games')
for c, g in [('c_v05', 'g_v05'), ('c_v10', 'g_v10'), ('c_v15', 'g_v15'), ('c_acc_peak', 'g_acc_peak'),
             ('c_peak_decel_z', 'g_peak_decel'), ('c_stop_dist_z', 'g_stop_dist'),
             ('c_stop_dist_norm_z', 'g_stop_dist_norm'), ('c_stop_time_z', 'g_stop_time'),
             ('forty', 'g_v10'), ('ten_yd_split', 'g_v10')]:
    r, ci, p, n = boot(c, g)
    print(f'  {c:20s} -> {g:18s} r={r:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={n}')

print('\nGame features vs separation over expected:')
for g in G:
    r, ci, p, n = boot(g, 'soe')
    print(f'  {g:18s} r={r:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={n}')
