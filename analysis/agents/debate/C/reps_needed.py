"""Option C credibility checks on the signal map.
1) Spearman-Brown 'reps needed' to reach reliability 0.75 from single-rep ICC(2,1) (test-retest rows), with CI.
2) Disattenuated transfer r / sqrt(rel_combine * rel_game) and projected observed r if the Combine ran k75 reps.
3) Attempt-order effect (rep 2 - rep 1) for drills with repeats: paired mean shift in within-player SD units.
4) Repeat coverage per drill (share of players given >= 2 reps).
Run from project root. Outputs: reps_needed.csv, order_effect.csv, coverage.csv, reps_needed.png (this folder).
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
AU = 'analysis/agents/audit/'; OUT = 'analysis/agents/debate/C/'
S = pd.read_csv(AU + 'signal_map_full.csv')
A = pd.read_parquet(AU + 'combine_attempts.parquet')
GREL = {'g_top': .95, 'g_v05': .90, 'g_v10': .97, 'g_acc': .98, 'g_dec': .98}  # from signal_map_log.txt

def inv_sb(rel, k):  # mean-of-k reliability -> single-rep ICC
    return rel / (k - (k - 1) * rel)
def k_for(icc, target=.75):
    return np.where(icc > 0, target * (1 - icc) / (icc * (1 - target)), np.inf)
def sb(icc, k):
    return k * icc / (1 + (k - 1) * icc)

T = S[S.rel_source == 'test-retest'].copy()
k = T.attempts_per_player
T['icc1'] = T.icc21
T['icc1_lo'] = inv_sb(T.rel_lo, k); T['icc1_hi'] = inv_sb(T.rel_hi, k)
T['k75'] = k_for(T.icc1); T['k75_best'] = k_for(T.icc1_hi); T['k75_worst'] = k_for(T.icc1_lo)
T['g_rel'] = T.game_measure.map(GREL)
ok = T.transfer_r.notna() & (T.reliability >= .3)
T.loc[ok, 'r_disatt'] = T.transfer_r / np.sqrt(T.reliability * T.g_rel)
T.loc[ok, 'r_dis_lo'] = T.transfer_lo / np.sqrt(T.reliability * T.g_rel)
T.loc[ok, 'r_dis_hi'] = T.transfer_hi / np.sqrt(T.reliability * T.g_rel)
kk = np.minimum(np.ceil(T.k75.replace(np.inf, np.nan)), 6)
T['rel_at_k75cap6'] = sb(T.icc1, kk)
T.loc[ok, 'r_proj_k75'] = T.r_disatt * np.sqrt(T.rel_at_k75cap6 * T.g_rel)
cols = ['drill', 'measure', 'n_rel', 'attempts_per_player', 'icc1', 'icc1_lo', 'icc1_hi', 'reliability', 'k75', 'k75_best',
        'k75_worst', 'transfer_r', 'transfer_lo', 'transfer_hi', 'transfer_q', 'r_disatt', 'r_dis_lo', 'r_dis_hi',
        'r_proj_k75', 'delta_R2', 'class']
T = T[cols].sort_values(['drill', 'measure'])
T.round(3).to_csv(OUT + 'reps_needed.csv', index=False)
pd.set_option('display.width', 250)
print(T.round(2).to_string(index=False))

# proxy-reliability spotlight: WR go-route peak speed (ceiling only)
g = S[(S.drill.str.contains('GO_ROUTE')) & (S.measure == 'peak_speed')]
for _, r in g.iterrows():
    print('\nGO-ROUTE', r.drill, 'proxy rel', r.reliability, 'r', r.transfer_r, 'disatt (proxy rel is a lower bound -> upper-ish)',
          round(r.transfer_r / np.sqrt(max(r.reliability, .3) * .95), 2))

# 3) order effect
rows = []
MEAS = ['peak_speed', 'v05', 'v10', 'peak_acc', 'peak_dec', 'duration', 'mean_speed']
for dr, a in A.groupby('drill'):
    two = a[a.attempt_no <= 2].pivot_table(index='nfl_id', columns='attempt_no', values=MEAS)
    if 2 not in two.columns.get_level_values(1): continue
    for m in MEAS:
        d = (two[(m, 2)] - two[(m, 1)]).dropna()
        if len(d) < 30: continue
        t, p = stats.ttest_1samp(d, 0)
        rows.append(dict(drill=dr, measure=m, n=len(d), mean_shift=d.mean(), shift_in_between_sd=d.mean() / a[m].std(),
                         p=p))
O = pd.DataFrame(rows); O.round(4).to_csv(OUT + 'order_effect.csv', index=False)
print('\nORDER EFFECT (rep2 - rep1)'); print(O.round(3).to_string(index=False))

# 4) coverage
C = A.groupby(['drill', 'nfl_id']).size().groupby('drill').agg(players='size', mean_reps='mean',
                                                                   share_2plus=lambda s: (s >= 2).mean())
C.round(3).to_csv(OUT + 'coverage.csv')
big = C[C.players >= 40]
print('\nCOVERAGE: drills with >=40 players:', len(big), '| with >=50% players repeated:', (big.share_2plus >= .5).sum(),
      '| median share repeated:', round(big.share_2plus.median(), 3))

# figure: reps needed dumbbell for peak-speed-type measures
P = T[T.measure.isin(['peak_speed', 'peak_acc', 'peak_dec', 'v10'])].copy()
P['lab'] = P.drill.str.replace('_', ' ').str.title().str.slice(0, 34) + ' | ' + P.measure
P['k75c'] = P.k75.clip(upper=12); P = P.sort_values('k75c')
fig, ax = plt.subplots(figsize=(8, 7))
ax.hlines(range(len(P)), P.k75_best.clip(upper=12), P.k75_worst.clip(upper=12), color='#bbb', lw=3)
ax.scatter(P.k75c, range(len(P)), c=np.where(P.k75c <= 2, '#1b7837', np.where(P.k75c <= 4, '#e08214', '#b2182b')), zorder=3, s=40)
ax.axvline(1, ls=':', c='k'); ax.axvline(2, ls='--', c='k', lw=.8)
ax.set_yticks(range(len(P))); ax.set_yticklabels(P.lab, fontsize=7)
ax.set_xlabel('Reps a player must run for reliability 0.75 (Spearman-Brown; capped at 12)')
ax.set_title('How many reps does each Combine tracking measure need?\n(dotted = 1 rep, dashed = 2 reps, today\'s maximum)', fontsize=10)
plt.tight_layout(); plt.savefig(OUT + 'reps_needed.png', dpi=150)
