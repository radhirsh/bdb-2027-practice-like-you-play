"""Plant & Drive -- frozen primary test (verdict #2) and measurement layer (verdict #3).

Run from the project root:  .venv\\Scripts\\python.exe analysis\\final\\primary\\primary.py

Inputs (raw-derived, produced by earlier agents from data/nfl-big-data-bowl-2027/):
  analysis/agents/db/combine_bp_attempts.parquet   one row per Combine BACK_PEDAL 45/90 attempt (combine_bp.py)
  analysis/agents/db/game_db_plays.parquet         one row per in-game DB backpedal->break transition (game_db.py)
  analysis/agents/debate/A/a1_combine_attempts.parquet  Savitzky-Golay re-measure (sensitivity only; a1_combine_sg.py)
  analysis/agents/db/transfer.csv                  the DB agent's 17-test Combine->game family (for Holm)
  data/nfl-big-data-bowl-2027/{players,combine_results,player_play}.csv

Definitions (frozen):
  Combine Drive  = c_v05: speed 0.5 s after the plant, z-scored within drill x break side, averaged within
                   drill per player, then mean of the 45-degree and 90-degree drill scores.
  DRIVE+         = doe05: player mean of the residual of in-game v0.5 on coverage assignment, man/zone,
                   before-throw flag, B-splines of backpedal speed / turn angle / backpedal length, season.
  Primary model  = z(DRIVE+) ~ z(Combine Drive) + safety + z(weight), OLS with HC3 SEs; DBs with >= 30 transitions.
Outputs (this folder): primary_results.csv, measurement.csv, loco.csv, summary.json,
  fig_added_variable.png, fig_forest.png
"""
import json, os
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

OUT = 'analysis/final/primary/'; D = 'data/nfl-big-data-bowl-2027/'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2027)
N_PERM, N_BOOT, N_SPLIT = 10_000, 2_000, 20
def z(v): return (v - v.mean()) / v.std()
def sb(r, k): return k * r / (1 + (k - 1) * r)
def k_for(r, target=.75): return np.inf if r <= 0 else target * (1 - r) / (r * (1 - target))

# ---------------------------------------------------------------- 1. Combine Drive (from attempts)
A = pd.read_parquet('analysis/agents/db/combine_bp_attempts.parquet')
A['v05_z'] = A.groupby(['drill', 'side']).v05.transform(z)          # raw z within drill & break side
c45 = A[A.drill == 'bp45'].groupby('nfl_id').v05_z.mean(); c90 = A[A.drill == 'bp90'].groupby('nfl_id').v05_z.mean()
CP = pd.DataFrame({'c45_v05': c45, 'c90_v05': c90}); CP['c_v05'] = CP.mean(axis=1)
# smoothing variant (sensitivity only): SG-filtered v0.5, z within drill, mean over all attempts
SG = pd.read_parquet('analysis/agents/debate/A/a1_combine_attempts.parquet')
CP = CP.join(SG.groupby('nfl_id').v05_z.mean().rename('sg_v05_z'), how='outer')

# ---------------------------------------------------------------- 2. game DRIVE+ (from transitions)
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'coverage_assignment', 'team_coverage_man_zone'], low_memory=False)
G = pd.read_parquet('analysis/agents/db/game_db_plays.parquet').merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')
G['cov'] = G.coverage_assignment.fillna('NA'); G['mz'] = G.team_coverage_man_zone.fillna('NA')
G = G.dropna(subset=['b_v05', 'b_speed', 'b_turn']).copy()
ctx = smf.ols('b_v05 ~ C(cov) + C(mz) + b_before_pf + bs(b_speed, df=4) + bs(b_turn, df=4) + bs(b_len, df=3) + C(season)', G).fit()
G['doe05'] = ctx.resid
GP = G.groupby('nfl_id').agg(doe05=('doe05', 'mean'), n_bp=('doe05', 'size'))

# ---------------------------------------------------------------- 3. analysis table
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id'); cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
X = CP.join(GP, how='inner').join(pl[['nfl_position', 'draft_year', 'draft_overall_pick']]).join(cr[['combine_weight', 'forty', 'ten_yd_split']])
X = X[X.nfl_position.isin(['CB', 'SS', 'FS', 'DB']) & (X.n_bp >= 30)].dropna(subset=['c_v05', 'doe05', 'combine_weight']).copy()
X['safety'] = (X.nfl_position != 'CB').astype(float); X['lpick'] = np.log(X.draft_overall_pick.fillna(260))
X.to_csv(OUT + 'analysis_players.csv')
n_trans = int(G[G.nfl_id.isin(X.index)].doe05.notna().sum())

def design(d, c='c_v05', ctrl=('safety', 'combine_weight')):
    Z = pd.DataFrame({'cz': z(d[c])}, index=d.index)
    for k in ctrl: Z[k] = d[k] if k == 'safety' else z(d[k])
    if 'safety' in Z and Z.safety.nunique() < 2: Z = Z.drop(columns='safety')
    return sm.add_constant(Z)
def fit(d, c='c_v05', g='doe05', ctrl=('safety', 'combine_weight'), label='', group='', cov='HC3'):
    d = d.dropna(subset=[c, g, *ctrl])
    f = sm.OLS(z(d[g]), design(d, c, ctrl)).fit(cov_type=cov); lo, hi = f.conf_int().loc['cz']
    return dict(label=label, group=group, combine=c, game=g, ctrl='+'.join(ctrl), n=len(d), beta=f.params.cz, lo=lo, hi=hi,
                p=f.pvalues.cz, se=f.bse.cz)
R = []
prim = fit(X, label='Primary (HC3)', group='primary'); R.append(prim)
hc1 = fit(X, label='Primary (HC1, verdict spec)', group='primary', cov='HC1')

# permutation (10,000): permute Combine Drive, refit (same as A's a2 test)
Xd = design(X).to_numpy(); y = z(X.doe05).to_numpy(); cz = Xd[:, 1].copy(); bperm = np.empty(N_PERM)
for i in range(N_PERM):
    Xd[:, 1] = rng.permutation(cz); bperm[i] = np.linalg.lstsq(Xd, y, rcond=None)[0][1]
Xd[:, 1] = cz
p_perm = (np.sum(np.abs(bperm) >= abs(prim['beta'])) + 1) / (N_PERM + 1)
q = np.quantile(np.abs(bperm), .95)
R.append(dict(prim, label='Permutation-equivalent (beta +/- perm. 95% |beta| null)', group='primary', lo=prim['beta'] - q,
              hi=prim['beta'] + q, p=p_perm))

# Holm across the DB agent's 17-test family; the c_v05 -> b_v05_adj row is the primary's slot
FAM = pd.read_csv('analysis/agents/db/transfer.csv')
holm_orig = multipletests(FAM.p, method='holm')[1]
slot = FAM.index[(FAM['combine'] == 'c_v05') & (FAM['game'] == 'b_v05_adj')][0]
F2 = FAM.copy(); F2.loc[slot, 'p'] = prim['p']; holm_sub = multipletests(F2.p, method='holm')[1]
F3 = FAM.copy(); F3.loc[slot, 'p'] = p_perm; holm_perm = multipletests(F3.p, method='holm')[1]
FAM['p_holm_with_primary_hc3'] = holm_sub; FAM['p_holm_with_primary_perm'] = holm_perm
FAM.to_csv(OUT + 'holm_family.csv', index=False)

# control sets on a common n (rows with forty and ten_yd_split; lpick fills undrafted = 260)
XC = X.dropna(subset=['forty', 'ten_yd_split'])
base = ('safety', 'combine_weight')
for extra in [(), ('forty',), ('ten_yd_split',), ('lpick',), ('forty', 'lpick'), ('forty', 'ten_yd_split'),
              ('ten_yd_split', 'lpick'), ('forty', 'ten_yd_split', 'lpick')]:
    lab = 'Common n: no extra control' if not extra else 'Common n: +' + ' +'.join(extra)
    R.append(fit(XC, ctrl=base + extra, label=lab, group='controls'))
for pos, d in [('CB', X[X.safety == 0]), ('S', X[X.safety == 1])]:
    R.append(fit(d, label=f'{pos} only', group='position'))
for yr in sorted(X.draft_year.unique()):
    R.append(fit(X[X.draft_year == yr], label=f'Class {yr}', group='class'))
for yr in sorted(X.draft_year.unique()):
    R.append(fit(X[X.draft_year != yr], label=f'Drop class {yr}', group='leave-one-class-out'))
R.append(fit(X.dropna(subset=['sg_v05_z']), c='sg_v05_z', label='Smoothing variant (SG filter) [sensitivity]', group='sensitivity'))
T = pd.DataFrame(R); T.to_csv(OUT + 'primary_results.csv', index=False)

# ---------------------------------------------------------------- 4. leave-one-draft-class-out prediction
def loco(d):
    yv = d.doe05.to_numpy(); cls = d.draft_year.to_numpy()
    B = np.column_stack([np.ones(len(d)), d.safety, d.combine_weight]); Fm = np.column_stack([B, d.c_v05])
    eb, ef = np.empty(len(d)), np.empty(len(d))
    for c in np.unique(cls):
        tr, te = cls != c, cls == c
        eb[te] = yv[te] - B[te] @ np.linalg.lstsq(B[tr], yv[tr], rcond=None)[0]
        ef[te] = yv[te] - Fm[te] @ np.linalg.lstsq(Fm[tr], yv[tr], rcond=None)[0]
    out = {'pooled': 1 - (ef ** 2).sum() / (eb ** 2).sum()}
    for c in np.unique(cls): out[int(c)] = 1 - (ef[cls == c] ** 2).sum() / (eb[cls == c] ** 2).sum()
    return out
lo_obs = loco(X); lb = []
for _ in range(N_BOOT):   # players resampled within class so every class is held out each time
    idx = np.concatenate([rng.choice(np.flatnonzero(X.draft_year.to_numpy() == c), (X.draft_year == c).sum()) for c in sorted(X.draft_year.unique())])
    lb.append(loco(X.iloc[idx]))
LB = pd.DataFrame(lb)
LO = pd.DataFrame({'held_out': list(lo_obs), 'sse_reduction': list(lo_obs.values()),
                   'lo': [LB[k].quantile(.025) for k in lo_obs], 'hi': [LB[k].quantile(.975) for k in lo_obs],
                   'share_boot_gt0': [(LB[k] > 0).mean() for k in lo_obs]})
LO.to_csv(OUT + 'loco.csv', index=False)

# ---------------------------------------------------------------- 5. measurement layer
a45 = A[A.drill == 'bp45']
W_raw = a45.pivot_table(index='nfl_id', columns='side', values='v05').dropna()   # left (-1) / right (+1)
W_z = a45.pivot_table(index='nfl_id', columns='side', values='v05_z').dropna()
def icc(W):
    Y = np.asarray(W, float); n, k = Y.shape; gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse), (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)   # ICC(3,1), ICC(2,1)
side_gap = (W_raw[1.0] - W_raw[-1.0]).mean()

# Combine composite reliability (weights 1/4,1/4 on the two 45 reps, 1/2 on the 90 score); true-score
# covariance = observed cross-rep covariances, rep true variance = mean cross-rep covariance.
R3 = W_z.rename(columns={-1.0: 'L45', 1.0: 'R45'}).join(c90.rename('S90'), how='inner')
wts = np.array([.25, .25, .5])
def comp_rel(M):
    C = np.cov(M, rowvar=False); off = C[np.triu_indices(3, 1)].mean(); Ct = C.copy(); np.fill_diagonal(Ct, off)
    return wts @ Ct @ wts / (wts @ C @ wts)
# game split-half (pre-drawn N_SPLIT random halves per analytic player)
gv = {pid: d.doe05.dropna().to_numpy() for pid, d in G[G.nfl_id.isin(X.index)].groupby('nfl_id')}
HA = np.empty((len(X), N_SPLIT)); HB = np.empty((len(X), N_SPLIT))
for i, pid in enumerate(X.index):
    v = gv[pid]; h = len(v) // 2
    for s in range(N_SPLIT):
        pr = rng.permutation(len(v)); HA[i, s] = v[pr[:h]].mean(); HB[i, s] = v[pr[h:]].mean()
def game_rel(ix):
    r = np.mean([np.corrcoef(HA[ix, s], HB[ix, s])[0, 1] for s in range(N_SPLIT)]); return sb(r, 2)

icc_c_raw, icc_a_raw = icc(W_raw); icc_c_z, icc_a_z = icc(W_z)
rel_c = comp_rel(R3.to_numpy()); rel_g = game_rel(np.arange(len(X)))
beta_dis = prim['beta'] / np.sqrt(rel_c * rel_g)
# bootstrap: players resampled (Combine reps over all players with reps; beta + game rel over analytic players)
bt = []
Xpos = {pid: i for i, pid in enumerate(X.index)}; R3a = R3.reindex(X.index)
for _ in range(N_BOOT):
    i45 = rng.integers(0, len(W_raw), len(W_raw)); iR3 = rng.integers(0, len(R3), len(R3)); ix = rng.integers(0, len(X), len(X))
    ic_r, ia_r = icc(W_raw.iloc[i45]); ic_z, ia_z = icc(W_z.iloc[i45])
    Xb = X.iloc[ix].reset_index(drop=True)
    yb = z(Xb.doe05).to_numpy(); Db = design(Xb).to_numpy(); bb = np.linalg.lstsq(Db, yb, rcond=None)[0][1]
    rc = comp_rel(R3.iloc[iR3].to_numpy()); rg = game_rel(ix); bd = bb / np.sqrt(max(rc, 1e-3) * rg)
    bt.append(dict(icc_c_raw=ic_r, icc_a_raw=ia_r, icc_c_z=ic_z, icc_a_z=ia_z, R75_a_raw=k_for(ia_r), R75_c_raw=k_for(ic_r),
                   R75_a_z=k_for(ia_z), R75_c_z=k_for(ic_z), rel_c=rc, rel_g=rg, beta=bb, beta_dis=bd,
                   beta_k4=bd * np.sqrt(sb(ia_z, 4) * rg), beta_k6=bd * np.sqrt(sb(ia_z, 6) * rg)))
BT = pd.DataFrame(bt)
obs = dict(icc_c_raw=icc_c_raw, icc_a_raw=icc_a_raw, icc_c_z=icc_c_z, icc_a_z=icc_a_z, R75_a_raw=k_for(icc_a_raw),
           R75_c_raw=k_for(icc_c_raw), R75_a_z=k_for(icc_a_z), R75_c_z=k_for(icc_c_z), rel_c=rel_c, rel_g=rel_g,
           beta=prim['beta'], beta_dis=beta_dis, beta_k4=beta_dis * np.sqrt(sb(icc_a_z, 4) * rel_g),
           beta_k6=beta_dis * np.sqrt(sb(icc_a_z, 6) * rel_g))
M = pd.DataFrame({'estimate': obs, 'lo': BT.quantile(.025), 'hi': BT.quantile(.975)})
M.to_csv(OUT + 'measurement.csv')

# ---------------------------------------------------------------- 6. summary
r4 = lambda v: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), 4)
row = lambda lab: {k: r4(v) if isinstance(v, (float, np.floating)) else v for k, v in T.set_index('label').loc[lab].to_dict().items()}
S = dict(
    definitions=dict(combine_drive='c_v05 = mean(45-deg, 90-deg) of v0.5 z within drill x break side',
                     drive_plus='doe05 = player mean residual of game v0.5 on context', model='z(doe05) ~ z(c_v05) + safety + z(weight), OLS HC3',
                     min_transitions=30),
    data=dict(n_players=len(X), n_cb=int((X.safety == 0).sum()), n_s=int((X.safety == 1).sum()), n_transitions_analytic=n_trans,
              n_transitions_all=int(G.doe05.notna().sum()), n_players_game_all=int(G.nfl_id.nunique()), context_R2=r4(ctx.rsquared)),
    primary=dict(beta=r4(prim['beta']), ci=[r4(prim['lo']), r4(prim['hi'])], p_hc3=r4(prim['p']), n=prim['n'],
                 p_hc1=r4(hc1['p']), ci_hc1=[r4(hc1['lo']), r4(hc1['hi'])], p_perm=r4(p_perm), n_perm=N_PERM),
    holm=dict(family='analysis/agents/db/transfer.csv: 17 Combine->game tests (12 DB backpedal/route-run pairs, 2 catch-point closing, '
                     'forty->route gain, forty->backpedal speed, three-cone->transition time), controls safety+weight, HC3',
              p_holm_original_c_v05_row=r4(holm_orig[slot]), p_holm_with_primary_hc3=r4(holm_sub[slot]),
              p_holm_with_primary_perm=r4(holm_perm[slot])),
    controls_common_n={r['label']: dict(beta=r4(r['beta']), p=r4(r['p']), n=r['n']) for r in R if r['group'] == 'controls'},
    position={r['label']: dict(beta=r4(r['beta']), ci=[r4(r['lo']), r4(r['hi'])], p=r4(r['p']), n=r['n']) for r in R if r['group'] == 'position'},
    by_class={r['label']: dict(beta=r4(r['beta']), ci=[r4(r['lo']), r4(r['hi'])], p=r4(r['p']), n=r['n']) for r in R if r['group'] in ('class', 'leave-one-class-out')},
    loco_prediction={str(k): dict(sse_reduction=r4(v), ci=[r4(LB[k].quantile(.025)), r4(LB[k].quantile(.975))]) for k, v in lo_obs.items()},
    smoothing_sensitivity=row('Smoothing variant (SG filter) [sensitivity]'),
    measurement=dict(n_players_45_both_sides=len(W_raw), side_mean_gap_right_minus_left_yds=r4(side_gap),
                     **{k: dict(est=r4(M.estimate[k]), ci=[r4(M.lo[k]), r4(M.hi[k])]) for k in M.index},
                     note='ICC from the two 45-deg reps split by break side (left/right). R75 = Spearman-Brown reps for 0.75. '
                          'rel_c = reliability of the weighted c_v05 composite; rel_g = split-half (SB) DRIVE+ reliability. '
                          'beta_dis = beta/sqrt(rel_c*rel_g); beta_k = beta_dis*sqrt(SB(ICC_abs_z,k)*rel_g).'),
)
json.dump(S, open(OUT + 'summary.json', 'w'), indent=2)
print(json.dumps(S, indent=1))
print(T.round(3).to_string(index=False)); print(LO.round(3).to_string(index=False)); print(M.round(3).to_string())

# ---------------------------------------------------------------- 7. figures (Okabe-Ito blue/vermillion, + marker shape)
plt.rcParams.update({'font.size': 13, 'axes.titlesize': 15, 'axes.labelsize': 13, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'CB': '#0072B2', 'S': '#D55E00'}; MK = {'CB': 'o', 'S': '^'}
# (a) added-variable plot
Dm = design(X); ctl = Dm.drop(columns='cz'); yz = z(X.doe05)
ex = sm.OLS(Dm.cz, ctl).fit().resid; ey = sm.OLS(yz, ctl).fit().resid
av = sm.OLS(ey, sm.add_constant(ex)).fit(cov_type='HC3')
fig, ax = plt.subplots(figsize=(8.5, 6.5))
for pos, m in [('CB', X.safety == 0), ('S', X.safety == 1)]:
    ax.scatter(ex[m], ey[m], s=55, c=COL[pos], marker=MK[pos], alpha=.8, edgecolor='white', lw=.8,
               label=f'{"Cornerbacks" if pos == "CB" else "Safeties"} (n={m.sum()})')
gx = np.linspace(ex.min(), ex.max(), 100); Pg = sm.add_constant(gx)
pr = av.get_prediction(Pg).summary_frame(alpha=.05)
ax.fill_between(gx, pr.mean_ci_lower, pr.mean_ci_upper, color='#555555', alpha=.18, lw=0, label='95% CI (HC3)')
ax.plot(gx, pr['mean'], c='#222222', lw=2.2)
ax.axhline(0, c='#bbbbbb', lw=.8, zorder=0); ax.axvline(0, c='#bbbbbb', lw=.8, zorder=0)
ax.set_xlabel('Combine Drive (SD), net of safety + weight'); ax.set_ylabel('Game DRIVE+ (SD), net of safety + weight')
ax.set_title(f'Faster after the Combine plant, faster after the game plant:\n'
             f'β = {prim["beta"]:.2f} SD/SD [{prim["lo"]:.2f}, {prim["hi"]:.2f}], HC3 p = {prim["p"]:.3f}, perm p = {p_perm:.3f}, n = {prim["n"]}',
             loc='left', fontsize=14)
ax.legend(frameon=False, loc='upper left', fontsize=11)
fig.text(.01, .01, 'Added-variable plot. Combine reliability ≈ %.2f: a faint signal, not a player ranking.' % rel_c, fontsize=10, color='#555555')
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(OUT + 'fig_added_variable.png', dpi=200); plt.close(fig)
# (b) forest plot
order = ['primary', 'controls', 'position', 'class', 'leave-one-class-out', 'sensitivity']
Tf = T.copy(); Tf['g'] = Tf.group.map({g: i for i, g in enumerate(order)}); Tf = Tf.sort_values('g', kind='stable').reset_index(drop=True)
ypos = []; yv = 0; prev = None
for g in Tf.group:
    if prev is not None and g != prev: yv += .7
    ypos.append(yv); yv += 1; prev = g
ypos = -np.array(ypos)
fig, ax = plt.subplots(figsize=(12, 11))
for i, r in Tf.iterrows():
    sens = r.group == 'sensitivity'; c = '#777777' if sens else ('#0072B2' if r.group != 'primary' else '#000000')
    ax.plot([r.lo, r.hi], [ypos[i]] * 2, c=c, lw=2.2, ls='--' if sens else '-')
    ax.scatter(r.beta, ypos[i], s=70 if r.group == 'primary' else 50, c='white' if sens else c, edgecolor=c, lw=1.8, zorder=3,
               marker='D' if r.group == 'primary' else 'o')
    ax.text(1.02, ypos[i], f'{r.beta:+.2f}   p={r.p:.3f}   n={r.n}', va='center', fontsize=11, color='#333333',
            transform=ax.get_yaxis_transform())
ax.axvline(0, c='#999999', lw=1); ax.axvline(prim['beta'], c='#000000', lw=.8, ls=':')
ax.set_yticks(ypos); ax.set_yticklabels(Tf.label, fontsize=11); ax.set_xlim(-0.65, 0.85)
ax.set_xlabel('β: SD of game DRIVE+ per SD of Combine Drive (95% CI)')
fig.suptitle('Combine Drive → DRIVE+ is positive in almost every cut,\nbut the intervals are wide and 2024 and corners carry it',
             x=.01, ha='left', fontsize=16)
fig.text(.01, .01, 'Primary: safety + weight controls, HC3. Control sets share one n. Dashed/hollow = smoothing variant (sensitivity only, not a headline).',
         fontsize=9.5, color='#555555')
fig.tight_layout(rect=(0, .02, .80, 1)); fig.savefig(OUT + 'fig_forest.png', dpi=200); plt.close(fig)
