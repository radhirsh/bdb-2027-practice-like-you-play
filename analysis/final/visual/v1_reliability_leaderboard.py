"""Verdict analysis #5 (part 1): DRIVE+ split-half reliability vs number of transitions, empirical-Bayes shrinkage,
CB leaderboard (CSV + table figure). DRIVE+ = b_v05_doe (speed 0.5 s after the plant, over expected, yd/s)."""
import sys; sys.path.insert(0, 'analysis/final/visual')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from vis_common import *

style(); rng = np.random.default_rng(2027)
G = pd.read_parquet('analysis/agents/debate/A/a2_game_doe_plays.parquet')
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id')
G = G.join(pl.nfl_position, on='nfl_id')
COL = 'b_v05_doe'

# ---------------- 1. reliability curve ----------------
NS = [10, 20, 30, 50, 75, 100, 150]
pool = {k: v[COL].to_numpy() for k, v in G.groupby('nfl_id') if len(v) >= 150}
ids = np.array(list(pool)); print('players with >=150 transitions:', len(ids))

def sb_once(n, players):
    a, b = [], []
    for k in players:
        v = rng.choice(pool[k], n, replace=False); h = n // 2
        a.append(v[:h].mean()); b.append(v[h:2 * h].mean())
    r = np.corrcoef(a, b)[0, 1]
    return 2 * r / (1 + r)

rows = []
for n in NS:
    point = np.mean([sb_once(n, ids) for _ in range(300)])                               # subsampling only
    boot = np.array([sb_once(n, rng.choice(ids, len(ids), replace=True)) for _ in range(1000)])  # + player bootstrap
    rows.append(dict(n_transitions=n, reliability=point, lo95=np.percentile(boot, 2.5), hi95=np.percentile(boot, 97.5),
                     lo80=np.percentile(boot, 10), hi80=np.percentile(boot, 90), n_players=len(ids)))
    print(rows[-1], flush=True)
R = pd.DataFrame(rows)
# analytic Spearman-Brown projection from variance components of the same player pool
g = G[G.nfl_id.isin(ids)].groupby('nfl_id')[COL].agg(['mean', 'var', 'size'])  # same 62-player pool
sig2 = np.average(g['var'], weights=g['size'] - 1)
tau2_db = max(g['mean'].var() - np.mean(sig2 / g['size']), 1e-9)
icc1 = tau2_db / (tau2_db + sig2)
R['sb_projection'] = [n * icc1 / (1 + (n - 1) * icc1) for n in NS]
n75 = 0.75 * (1 - icc1) / (icc1 * 0.25)
R.to_csv(OUT + 'drive_reliability_curve.csv', index=False)
print('single-transition ICC', round(icc1, 4), 'n for 0.75 =', round(n75, 1))

fig, ax = plt.subplots(figsize=(12.5, 7.2))
ax.fill_between(R.n_transitions, R.lo95, R.hi95, color=BLUE, alpha=0.15, lw=0, label='95% bootstrap band')
ax.fill_between(R.n_transitions, R.lo80, R.hi80, color=BLUE, alpha=0.25, lw=0, label='80% bootstrap band')
nn = np.arange(5, 161)
ax.plot(nn, nn * icc1 / (1 + (nn - 1) * icc1), color=GREY, ls='--', lw=1.8, label=f'Spearman–Brown projection (single-transition ICC {icc1:.3f})')
ax.plot(R.n_transitions, R.reliability, 'o-', color=BLUE, lw=3, ms=9, label='Split-half reliability (Spearman–Brown)')
for _, r in R.iterrows():
    ax.annotate(f'{r.reliability:.2f}', (r.n_transitions, r.reliability), xytext=(0, 12), textcoords='offset points',
                ha='center', fontsize=12, color=BLUE, fontweight='bold')
ax.axhline(0.75, color=VERM, lw=1.5, ls=':')
ax.text(3, 0.755, 'reliability 0.75', color=VERM, ha='left', va='bottom', fontsize=12)
ax.set_xlim(0, 160); ax.set_ylim(0, 1); ax.set_xticks(NS)
ax.set_xlabel('Backpedal→break transitions per player'); ax.set_ylabel('Reliability of player DRIVE+')
r30, r50 = R.set_index('n_transitions').reliability[[30, 50]]
r100, r150 = R.set_index('n_transitions').reliability[[100, 150]]
ax.set_title(f'DRIVE+ is a slow-building trait: reliability {r50:.2f} at 50 transitions, {r150:.2f} at 150 (~12 games)', pad=48)
ax.text(0, 1.025, f'Split-half reliability (Spearman–Brown) of mean DRIVE+ for {len(ids)} DBs with ≥150 transitions; 300 random subsamples per point,\n'
        f'bands from 1,000 player bootstraps. A starting CB logs ~13 backpedal→break transitions per game.',
        transform=ax.transAxes, fontsize=12, color=DGREY)
ax.legend(loc='lower right', frameon=False)
source(fig, 'DRIVE+ = game speed 0.5 s after the plant, over expected')
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT + 'fig_drive_reliability_curve.png', dpi=150); plt.close(fig)

# ---------------- 2. empirical-Bayes shrinkage, CB leaderboard ----------------
CB = G[G.nfl_position == 'CB']
c = CB.groupby('nfl_id')[COL].agg(['mean', 'var', 'size']).rename(columns={'mean': 'raw', 'size': 'n'})
cc = c[c.n >= 10]
s2 = np.average(cc['var'], weights=cc.n - 1)                  # pooled within-player variance
mu = np.average(cc.raw, weights=cc.n)
tau2 = max(np.var(cc.raw, ddof=1) - np.mean(s2 / cc.n), 1e-9)  # method of moments between-player variance
c['B'] = tau2 / (tau2 + s2 / c.n)
c['drive_plus'] = mu + c.B * (c.raw - mu)
c['post_sd'] = np.sqrt(c.B * s2 / c.n)
c['lo80'] = c.drive_plus - 1.2816 * c.post_sd; c['hi80'] = c.drive_plus + 1.2816 * c.post_sd
print(f'EB (CBs): mu {mu:.3f}, tau {np.sqrt(tau2):.3f}, within sd {np.sqrt(s2):.3f}')
# teams
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'team_abbr'])
tm = CB[['game_id', 'play_id', 'nfl_id']].merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')
teams = tm.groupby('nfl_id').team_abbr.agg(lambda v: '/'.join(v.value_counts().index))
# Combine Drive z: c_v05 (45° + 90° mean of within-drill z of v0.5), standardised over all Combine DBs
P0 = pd.read_parquet('analysis/agents/db/combine_bp_players.parquet')
cv = P0[['c45_v05', 'c90_v05']].mean(axis=1); cz = (cv - cv.mean()) / cv.std()
cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
MIN_N = 50
L = c[c.n >= MIN_N].join(pl[['display_name', 'draft_year', 'draft_overall_pick']]).join(teams.rename('teams'))
L['combine_drive_z'] = cz.reindex(L.index); L['forty'] = cr.forty.reindex(L.index)
L = L.sort_values('drive_plus', ascending=False).reset_index()
L.insert(0, 'rank', np.arange(1, len(L) + 1))
L = L[['rank', 'nfl_id', 'display_name', 'teams', 'draft_year', 'draft_overall_pick', 'n', 'raw', 'drive_plus', 'lo80', 'hi80',
       'post_sd', 'B', 'combine_drive_z', 'forty']]
L.rename(columns={'raw': 'raw_drive_plus', 'B': 'shrink_weight', 'n': 'n_transitions'}).round(4).to_csv(OUT + 'drive_plus_leaderboard_cb.csv', index=False)
print(L.head(10).round(3).to_string()); print(L.tail(5).round(3).to_string()); print('CBs on board:', len(L))

# table figure: top 10 + bottom 5
T = pd.concat([L.head(10), L.tail(5)])
fig = plt.figure(figsize=(15, 10.2))
ax = fig.add_axes([0.02, 0.07, 0.96, 0.80]); ax.axis('off')
ncol = len(T) + 1.6
ax.set_xlim(0, 100); ax.set_ylim(ncol, -1.2)
cols = [(1, 'Rank', 'left'), (5, 'Player', 'left'), (23, 'Team(s)', 'left'), (37, 'Pick', 'right'), (45, 'Trans.', 'right'),
        (65, 'DRIVE+ [80% int.]', 'right'), (93.5, 'Combine\nDrive z', 'center')]
for xp, h, a in cols: ax.text(xp, -0.5, h, ha=a, va='center', fontsize=13, fontweight='bold', color=DGREY)
ax.text(78, -0.5, 'DRIVE+ (yd/s)', ha='center', va='center', fontsize=13, fontweight='bold', color=DGREY)
ax.plot([0, 100], [0.05, 0.05], color=DGREY, lw=1.2)
x0, x1 = 68, 88
lo_, hi_ = -0.35, 0.35
sx = lambda v: x0 + (v - lo_) / (hi_ - lo_) * (x1 - x0)
ax.plot([sx(mu)] * 2, [0.2, ncol - 0.3], color=GREY, lw=1, ls='--')
ax.text(sx(mu), ncol - 0.1, 'CB average', ha='center', va='top', fontsize=10, color=GREY)
y = 0.7
for k, (_, r) in enumerate(T.iterrows()):
    if k == 10:
        ax.text(50, y, '⋯', ha='center', va='center', fontsize=16, color=GREY); y += 0.8
    col = BLUE if r.drive_plus >= mu else VERM
    if k % 2 == 0 and k < 10 or (k >= 10 and k % 2 == 1):
        ax.add_patch(plt.Rectangle((0, y - 0.5), 100, 1, color='#F4F4F4', lw=0, zorder=0))
    pick = '—' if pd.isna(r.draft_overall_pick) else f'{int(r.draft_overall_pick)}'
    czs = '—' if pd.isna(r.combine_drive_z) else f'{r.combine_drive_z:+.1f}'
    ax.text(1, y, f'{int(r["rank"])}', va='center', fontsize=13)
    ax.text(5, y, r.display_name, va='center', fontsize=13, fontweight='bold')
    ax.text(23, y, r.teams, va='center', fontsize=12, color=DGREY)
    ax.text(37, y, pick, ha='right', va='center', fontsize=13)
    ax.text(45, y, f'{int(r.n)}', ha='right', va='center', fontsize=13)
    ax.text(65, y, f'{r.drive_plus:+.2f}  [{r.lo80:+.2f}, {r.hi80:+.2f}]', ha='right', va='center', fontsize=13, color=col)
    ax.plot([sx(r.lo80), sx(r.hi80)], [y, y], color=col, lw=3, alpha=0.6, solid_capstyle='round')
    ax.plot(sx(r.drive_plus), y, 'o', color=col, ms=9)
    zc = DGREY if pd.isna(r.combine_drive_z) else (BLUE if r.combine_drive_z >= 0.5 else VERM if r.combine_drive_z <= -0.5 else DGREY)
    ax.text(93.5, y, czs, ha='center', va='center', fontsize=13, color=zc, fontweight='bold' if zc != DGREY else 'normal')
    y += 1
[ax.text(sx(v), ncol + 0.15, f'{v:+.1f}', ha='center', va='top', fontsize=10, color=GREY) for v in (-0.3, 0.3)]
#, va='top', fontsize=10, color=GREY)
#, va='top', fontsize=10, color=GREY)
top = T.iloc[0]
fig.text(0.02, 0.955, 'Day-3 picks lead the shrunk DRIVE+ board, and the top two also top the Combine backpedal drill',
         fontsize=17, fontweight='bold', color='black')
fig.text(0.02, 0.918, f'Empirical-Bayes DRIVE+ for {len(L)} CBs with ≥{MIN_N} in-game backpedal→break transitions (2023–25), top 10 and bottom 5. '
         f'Prior: CB mean {mu:+.2f}, between-player SD {np.sqrt(tau2):.2f} yd/s.', fontsize=12, color=DGREY)
fig.text(0.02, 0.892, 'Combine Drive z = speed 0.5 s after the plant in the Combine backpedal 45°/90° drills (mean of drill z-scores), '
         'standardised across Combine DBs. Pick — = undrafted.', fontsize=12, color=DGREY)
source(fig, 'DRIVE+ = in-game speed 0.5 s after the plant, over expected (coverage, man/zone, backpedal speed, turn angle, season)')
fig.savefig(OUT + 'fig_drive_plus_leaderboard.png', dpi=150); plt.close(fig)
