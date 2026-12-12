"""Draft figures: (1) DB reliability + Combine->game transfer; (2) hidden-talent CV increments."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B, O, TX, T2 = '#257de0', '#f47230', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': T2, 'text.color': TX})
CR = pd.read_csv('analysis/agents/db/combine_reliability.csv').set_index('feature')
GR = pd.read_csv('analysis/agents/db/game_reliability.csv').set_index('game_measure')
T = pd.read_csv('analysis/agents/db/transfer.csv')
lab = {'bp_speed': 'Backpedal speed', 'plant_acc': 'Accel at plant', 'dip': 'Speed dip', 'reacc': 'Re-acceleration',
       'v05': 'Speed 0.5 s after plant', 'v10': 'Speed 1.0 s after plant', 'gain10': 'Speed gain in 1 s', 't_trans': 'Transition time'}
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={'width_ratios': [1, 1.15]})
k = list(lab); yy = np.arange(len(k))
ax[0].barh(yy + 0.2, CR.loc[k, 'SB_45'].clip(lower=0), 0.38, color=B, label='Combine (45° drill, 2 trials, n=119)')
ax[0].barh(yy - 0.2, GR.loc[['b_' + ('speed' if f == 'bp_speed' else f) for f in k], 'SB_reliability'], 0.38, color=O, label='Games (backpedal transitions, n≈100 DBs)')
ax[0].set_yticks(yy, [lab[f] for f in k]); ax[0].invert_yaxis(); ax[0].set_xlim(0, 1); ax[0].axvline(0.7, color=T2, lw=0.8, ls='--')
ax[0].set_xlabel('Split-half reliability (Spearman-Brown; negatives shown as 0)'); ax[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=1, frameon=False, fontsize=8)
ax[0].set_title('Reliability of the same measure, Combine vs games', loc='left')
S = T[T['game'].str.startswith('b_') & T['combine'].str.startswith('c_')].copy()
S['name'] = S['combine'].str[2:].map(lab)
yy = np.arange(len(S))
ax[1].errorbar(S.beta_sd, yy, xerr=[S.beta_sd - S.lo, S.hi - S.beta_sd], fmt='o', color=B, ms=6, capsize=0, lw=1.5)
ax[1].axvline(0, color=T2, lw=0.8); ax[1].set_yticks(yy, S.name); ax[1].invert_yaxis()
for i, r in enumerate(S.itertuples()):
    ax[1].text(0.62, i, f'p={r.p:.3f}  Holm={r.p_holm:.2f}', va='center', fontsize=7.5, color=T2)
ax[1].set_xlim(-0.45, 1.0); ax[1].set_xlabel('Std. beta, controls CB/S + weight (95% CI)')
ax[1].set_title('Combine->game transfer, DBs (n=102)', loc='left')
fig.text(0.01, 0.01, 'Game measures adjusted for coverage assignment, man/zone, before/after throw; players with 30+ transitions. Draft.', fontsize=7.5, color=T2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig('analysis/agents/db/fig_db_reliability_transfer.png', dpi=150)

H = pd.read_csv('analysis/agents/db/hidden_cv.csv')
fig, ax = plt.subplots(figsize=(7, 3.4))
M = H[~H.model.str.startswith('dR2')]
for j, (o, nm) in enumerate([('y_gs', 'log(1+games started)'), ('y_snap', 'log(1+snaps per season)')]):
    d = M[M.outcome == o]
    ax.errorbar(d.cv_R2, np.arange(4) + (j - 0.5) * 0.25, xerr=d.sd, fmt='o', color=[B, O][j], ms=6, lw=1.5, label=nm)
ax.set_yticks(range(4), ['Pick + position + year + size', '+ stopwatch tests', '+ Combine tracking', '+ stopwatch + tracking'])
ax.invert_yaxis(); ax.set_xlabel('Out-of-sample R² (5-fold CV x 50 repeats, mean ± SD), n=510'); ax.legend(frameon=False, fontsize=8, loc='lower right')
ax.set_title('Career usage: adding Combine measures to draft slot', loc='left')
fig.tight_layout(); fig.savefig('analysis/agents/db/fig_hidden_talent_cv.png', dpi=150)
