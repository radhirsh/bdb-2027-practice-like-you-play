"""Go-Route Speed: frozen primary test (#2), reliability bound (#4), shrunk PSOE leaderboard + animation cases (#5).

Implements analyses 2, 4 and 5 of analysis/agents/debate/judge/verdict2.md.

Run from the project root:
    .venv\\Scripts\\python.exe analysis\\final\\goroute\\goroute.py            # rebuild everything from the CSVs
    .venv\\Scripts\\python.exe analysis\\final\\goroute\\goroute.py --fast     # reuse the WR game cache if present

Inputs : data/nfl-big-data-bowl-2027/*.csv (all measures are rebuilt here); analysis/agents/audit/signal_map_full.csv
         (provenance only: the 215-test audit that selected this drill).
Outputs: analysis/final/goroute/  results.txt, wr_goroute.parquet, psoe_leaderboard.csv, robustness.csv,
         reliability.csv, animation_cases.json, fig_speed_ladder.png, fig_added_variable.png, fig_robustness_forest.png,
         fig_psoe_table.png, cache/wr_game_player_play.parquet

Definitions (frozen; identical to the D/audit pipeline)
  Combine attempt speed : centred 3-frame mean of s; attempts with smoothed speed > 12.5 yd/s, or < 11 moving frames
                          (> 0.5 yd/s), are dropped. Go-Route Speed = max over GO_ROUTE_RIGHT attempts.
  Tracked-40 peak       : max smoothed speed between movement start and the 40-yd mark, best attempt.
  Straight-stem speed   : max smoothed speed before the first break (heading > 30 deg off the initial 5-yd heading for
                          3 frames while > 1 yd/s). Forms = *_ROUTE_* drills with a break whose median stem is >= 15 yd
                          (gauntlet excluded: a crossing catch drill, not a route).
  Game per player-play  : max centred 3-frame speed in the 8 s after the snap (frames > 12.5 yd/s = NaN, >= 15 frames).
  g_top                 : mean over regular-season games of the per-game max (>= 5 games).
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pcomp
import pyarrow.csv as pc
import statsmodels.api as sm

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/final/goroute/'
CACHE = OUT + 'cache/'
os.makedirs(CACHE, exist_ok=True)
FAST = '--fast' in sys.argv
SEED = 2027
NPERM, NBOOT = 10_000, 5_000
MIN_ROUTES, MIN_GAMES_TABLE = 10, 8     # PSOE: games with >= 10 routes; table shows WRs with >= 8 such games
BLUE, ORANGE, GREY, DGREY, LGREY = '#0072B2', '#D55E00', '#8C8C8C', '#4D4D4D', '#D9D9D9'
SRC = 'Data: NFL Big Data Bowl 2027'
plt.rcParams.update({'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14, 'xtick.labelsize': 12,
                     'ytick.labelsize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans'})
_log = open(OUT + 'results.txt', 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); _log.write(s + '\n'); _log.flush()


# =====================================================================================================  players
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id')
cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
cs = pd.read_csv(D + 'player_career_successes.csv').set_index('nfl_id')
gm = pd.read_csv(D + 'games.csv')
REG = set(gm.loc[gm.season_type == 'REG', 'game_id'])
WR_IDS = pl.index[pl.nfl_position == 'WR'].to_numpy()

# =====================================================================================================  Combine
ct = pd.read_csv(D + 'combine_tracking.csv', usecols=['event_id', 'nfl_id', 'entity_type', 'time', 'drill_type',
                                                     'drill_name', 'x', 'y', 's'])
ct = ct[(ct.entity_type == 'PLAYER') & ct.nfl_id.isin(WR_IDS)
        & ct.drill_type.isin(['SKILL_DRILLS_WR', 'FORTY_YARD_DASH'])].sort_values(['event_id', 'time'])


def sm3(v):
    return pd.Series(v).rolling(3, center=True, min_periods=1).mean().to_numpy()


def attempt(d):
    """Peak speed, straight-stem peak speed and stem length for one drill attempt."""
    s, x, y = d.s.to_numpy(float), d.x.to_numpy(float), d.y.to_numpy(float)
    s3 = sm3(s)
    if s3.max() > 12.5 or (s3 > 0.5).sum() < 11:
        return None
    mv = np.flatnonzero(s3 > 0.5); a, b = mv[0], mv[-1]
    xs, ys = sm3(x), sm3(y)
    cum = np.r_[0, np.cumsum(np.hypot(np.diff(xs[a:b + 1]), np.diff(ys[a:b + 1])))]
    out = dict(peak=s3.max(), t_peak_idx=int(np.argmax(s3)))
    j5 = int(np.searchsorted(cum, 5.0))
    if j5 < len(cum):
        h0 = np.arctan2(ys[a + j5] - ys[a], xs[a + j5] - xs[a])
        h = np.arctan2(np.gradient(ys), np.gradient(xs))
        off = (np.degrees(np.abs((h - h0 + np.pi) % (2 * np.pi) - np.pi)) > 30) & (s3 > 1.0)
        off[:a + j5] = False; off[b + 1:] = False
        k = np.flatnonzero(np.convolve(off.astype(int), np.ones(3, int), 'valid') >= 3)
        brk = k[0] if len(k) else b
        out.update(stem_top=s3[a:brk + 1].max(), stem_len=cum[min(brk - a, len(cum) - 1)], has_break=len(k) > 0)
    return out


def forty_top(d):
    s, x = sm3(d.s.to_numpy(float)), d.x.to_numpy(float)
    mv = np.flatnonzero(s > 0.5)
    if len(mv) == 0:
        return None
    end = np.flatnonzero(np.abs(x - x[mv[0]]) >= 40)
    return s[mv[0]:end[0] + 1].max() if len(end) else None


rows, f40 = [], []
for (ev, pid, dt, dn), d in ct.groupby(['event_id', 'nfl_id', 'drill_type', 'drill_name'], sort=False):
    if dt == 'FORTY_YARD_DASH':
        t = forty_top(d)
        if t is not None:
            f40.append(dict(nfl_id=int(pid), c_top=t))
        continue
    m = attempt(d)
    if m:
        rows.append(dict(event_id=ev, nfl_id=int(pid), drill=dn, t0=d.time.iloc[0], **m))
A = pd.DataFrame(rows)
A['att'] = A.sort_values('t0').groupby(['nfl_id', 'drill']).cumcount() + 1
f40 = pd.DataFrame(f40).groupby('nfl_id').c_top.max()
GO = A[A.drill == 'GO_ROUTE_RIGHT']
go_best = GO.loc[GO.groupby('nfl_id').peak.idxmax()].set_index('nfl_id')
stem_med = A[A.has_break.fillna(False).astype(bool)].groupby('drill').stem_len.median()
FORMS_RULE = sorted(d for d, v in A.groupby('drill').has_break.mean().items()
                    if 'ROUTE' in d and d != 'GO_ROUTE_RIGHT' and v > 0.5 and stem_med.get(d, 0) >= 15)
STEM = A.groupby(['nfl_id', 'drill']).stem_top.max().unstack()

# =====================================================================================================  game tracking
GPP = CACHE + 'wr_game_player_play.parquet'


def build_game():
    """Per WR player-play top speed after the snap, streamed one season at a time (WR rows only)."""
    ids = pa.array(WR_IDS.astype(np.int32))
    parts = []
    for yr in (2023, 2024, 2025):
        rd = pc.open_csv(D + f'game_tracking_{yr}.csv', read_options=pc.ReadOptions(block_size=1 << 26),
                         convert_options=pc.ConvertOptions(
                             include_columns=['game_id', 'play_id', 'nfl_id', 's', 'event'],
                             column_types={'s': pa.float32(), 'game_id': pa.int64(), 'play_id': pa.int32(),
                                           'nfl_id': pa.int32(), 'event': pa.string()}))
        keep = []
        for b in rd:
            keep.append(b.filter(pcomp.is_in(b.column('nfl_id'), value_set=ids)))
        t = pa.Table.from_batches(keep); del keep
        gid, pid, nid = (t[c].to_numpy() for c in ('game_id', 'play_id', 'nfl_id'))
        s = t['s'].to_numpy(zero_copy_only=False).astype(float)
        snap = (t['event'].to_numpy(zero_copy_only=False) == 'ball_snap')
        del t
        n = len(s)
        new = np.ones(n, bool); new[1:] = (gid[1:] != gid[:-1]) | (pid[1:] != pid[:-1]) | (nid[1:] != nid[:-1])
        grp = np.cumsum(new) - 1; start = np.flatnonzero(new); idx = np.arange(n) - start[grp]
        sp_ = np.zeros(n, bool); sp_[1:] = ~new[1:]
        sn_ = np.zeros(n, bool); sn_[:-1] = ~new[1:]
        s3 = np.where(sp_ & sn_, (np.r_[np.nan, s[:-1]] + s + np.r_[s[1:], np.nan]) / 3, np.nan)
        s3[s3 > 12.5] = np.nan
        si = np.flatnonzero(snap)
        snap_idx = np.full(grp[-1] + 1, -1)
        first = pd.Series(idx[si]).groupby(grp[si]).min()
        snap_idx[first.index.to_numpy()] = first.to_numpy()
        k = idx - snap_idx[grp]
        ok = (snap_idx[grp] >= 0) & (k >= 0) & (k <= 80)
        df = pd.DataFrame({'g': grp[ok], 's3': s3[ok]})
        agg = df.groupby('g').agg(top=('s3', 'max'), nfr=('s3', 'size'))
        play = pd.DataFrame({'game_id': gid[start], 'play_id': pid[start], 'nfl_id': nid[start]})
        agg = play.iloc[agg.index].reset_index(drop=True).join(agg.reset_index(drop=True))
        agg = agg[agg.nfr >= 15].assign(season=yr)
        say(f'  game tracking {yr}: {n:,} WR frames -> {len(agg):,} player-plays')
        parts.append(agg); del df, s, s3, gid, pid, nid
    return pd.concat(parts, ignore_index=True)


say('=' * 100); say('GO-ROUTE SPEED - final analyses #2, #4, #5 (verdict2)'); say('=' * 100)
if FAST and os.path.exists(GPP):
    G = pd.read_parquet(GPP)
else:
    G = build_game(); G.to_parquet(GPP)
G = G[G.game_id.isin(REG)]
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'route_ran', 'rec_yards'])
pp = pp[pp.nfl_id.isin(WR_IDS)]
G = G.merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')

pg = G.groupby(['nfl_id', 'game_id']).top.max().groupby('nfl_id').agg(['mean', 'size'])
P = pd.DataFrame({'g_top': pg['mean'].where(pg['size'] >= 5), 'n_games': pg['size']})
P['plays_pg'] = G.groupby(['nfl_id', 'game_id']).size().groupby('nfl_id').mean()
RT = G[G.route_ran.notna()]
NC = RT[RT.rec_yards.fillna(0) <= 0]
GOg = RT[RT.route_ran == 'GO']
P['g_route_p90'] = RT.groupby('nfl_id').top.quantile(.9)
P['n_nc'] = NC.groupby('nfl_id').size()
P['g_nocatch_p90'] = NC.groupby('nfl_id').top.quantile(.9).where(P.n_nc >= 100)
P['n_go'] = GOg.groupby('nfl_id').size()
P['g_go90'] = GOg.groupby('nfl_id').top.quantile(.9).where(P.n_go >= 10)
P['n_route_games'] = RT.groupby('nfl_id').game_id.nunique()

W = pl.loc[WR_IDS, ['display_name', 'draft_year', 'draft_overall_pick']].join(
    cr[['forty', 'ten_yd_split', 'combine_weight', 'combine_height']]).join(
    go_best[['peak', 'event_id']].rename(columns={'peak': 'go', 'event_id': 'go_event_id'})).join(
    f40).join(STEM.add_prefix('stem_')).join(P).join(cs[['career_offensive_snaps']])
W['log_pick'] = np.log(W.draft_overall_pick.fillna(260))     # D coding: undrafted = 260
W['drafted'] = W.draft_overall_pick.notna()

say(f'\nCombine: {len(GO)} GO_ROUTE_RIGHT attempts by {GO.nfl_id.nunique()} WRs; tracked 40 for {f40.size} WRs.')
say(f'Game: {len(G):,} regular-season WR player-plays, {G.nfl_id.nunique()} WRs; {len(RT):,} routes.')

# =====================================================================================================  helpers
rng = np.random.default_rng(SEED)
BASE = ['forty', 'combine_weight']


def z(v):
    return (v - v.mean()) / v.std(ddof=1)


def hc3(X, y):
    """OLS with HC3 SEs. X includes a constant. Returns beta, se, OLS(classical) se."""
    XtXi = np.linalg.inv(X.T @ X); A_ = XtXi @ X.T
    b = A_ @ y; e = y - X @ b
    h = np.einsum('ij,ji->i', X, A_)
    V = A_ @ np.diag(e ** 2 / (1 - h) ** 2) @ A_.T
    s2 = e @ e / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(V)), np.sqrt(np.diag(XtXi) * s2)


def zfit(d, x, y, ctrl):
    """Standardised OLS (all z within the sample), HC3. Returns dict for focal x."""
    d = d.dropna(subset=[x, y] + ctrl)
    X = np.column_stack([np.ones(len(d))] + [z(d[c]).to_numpy() for c in [x] + ctrl])
    yy = z(d[y]).to_numpy()
    b, se, se_ols = hc3(X, yy)
    from scipy import stats
    df = len(d) - X.shape[1]
    t = b[1] / se[1]
    return dict(n=len(d), beta=b[1], lo=b[1] - stats.t.ppf(.975, df) * se[1], hi=b[1] + stats.t.ppf(.975, df) * se[1],
                p=2 * stats.t.sf(abs(t), df), p_ols=2 * stats.t.sf(abs(b[1] / se_ols[1]), df), pr=pcorr(d, x, y, ctrl))


def pcorr(d, x, y, ctrl):
    d = d.dropna(subset=[x, y] + ctrl)
    C = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in ctrl])
    rx = d[x].to_numpy(float) - C @ np.linalg.lstsq(C, d[x].to_numpy(float), rcond=None)[0]
    ry = d[y].to_numpy(float) - C @ np.linalg.lstsq(C, d[y].to_numpy(float), rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]


def boot_pcorr(d, x, y, ctrl, nb=NBOOT):
    d = d.dropna(subset=[x, y] + ctrl).reset_index(drop=True)
    return np.array([pcorr(d.iloc[rng.integers(0, len(d), len(d))], x, y, ctrl) for _ in range(nb)])


def fmt(o):
    return (f"n={o['n']:3d}  beta={o['beta']:+.3f} [{o['lo']:+.3f},{o['hi']:+.3f}]  p(HC3)={o['p']:.4f}  "
            f"p(OLS)={o['p_ols']:.4f}  partial r={o['pr']:+.3f}")


FOREST = []


def row(section, label, o, primary=False):
    FOREST.append(dict(section=section, label=label, primary=primary, **o))
    say(f'  {label:52s} {fmt(o)}')


# =====================================================================================================  #2 primary
say('\n' + '=' * 100); say('#2  FROZEN PRIMARY: z(g_top) ~ z(go) + z(forty) + z(weight), WRs, HC3'); say('=' * 100)
S = W.dropna(subset=['go', 'g_top'] + BASE).copy()
prim = zfit(S, 'go', 'g_top', BASE)
row('Primary', 'Primary (forty + weight)', prim, True)
say(f'  coefficients also: ' + ', '.join(f'{c} {zfit(S, c, "g_top", ["go"] + [b for b in BASE if b != c])["beta"]:+.3f}'
                                         for c in BASE))
say(f'  sample: {len(S)} WRs, classes {S.draft_year.value_counts().sort_index().to_dict()}, '
    f'undrafted {(~S.drafted).sum()}; raw-units slope '
    f'{sm.OLS(S.g_top, sm.add_constant(S[["go"] + BASE])).fit().params["go"]:+.3f} yd/s per yd/s')

# Freedman-Lane permutation of the HC3 t statistic
Xr = np.column_stack([np.ones(len(S))] + [z(S[c]).to_numpy() for c in BASE])
Xf = np.column_stack([Xr[:, 0], z(S.go).to_numpy(), Xr[:, 1:]])
yy = z(S.g_top).to_numpy()
fit_r = Xr @ np.linalg.lstsq(Xr, yy, rcond=None)[0]; e_r = yy - fit_r
Af = np.linalg.inv(Xf.T @ Xf) @ Xf.T; hf = np.einsum('ij,ji->i', Xf, Af)


def tstat(Y):
    B = Af @ Y; E = Y - Xf @ B
    return B[1] / np.sqrt(((Af[1][:, None] ** 2) * E ** 2 / (1 - hf[:, None]) ** 2).sum(0))


t_obs = tstat(yy[:, None])[0]
Yp = fit_r[:, None] + e_r[np.argsort(rng.random((len(yy), NPERM)), axis=0)]
t_perm = tstat(Yp)
p_perm = (1 + (np.abs(t_perm) >= abs(t_obs)).sum()) / (1 + NPERM)
say(f'  Freedman-Lane permutation (10,000, HC3 t={t_obs:.2f}): p = {p_perm:.4f}')

bs = boot_pcorr(S, 'go', 'g_top', BASE)
pr_lo, pr_hi = np.percentile(bs, [2.5, 97.5])
say(f'  partial r = {prim["pr"]:+.3f}, bootstrap 95% CI [{pr_lo:+.3f}, {pr_hi:+.3f}] ({NBOOT:,} player resamples)')


# leave-one-draft-class-out prediction
def loco(d):
    sse_b = sse_f = sst = 0.0
    for c in sorted(d.draft_year.unique()):
        tr, te = d[d.draft_year != c], d[d.draft_year == c]
        for cols, acc in ((BASE, 'b'), (BASE + ['go'], 'f')):
            Xt = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy(float)])
            bb = np.linalg.lstsq(Xt, tr.g_top.to_numpy(float), rcond=None)[0]
            pr_ = np.column_stack([np.ones(len(te)), te[cols].to_numpy(float)]) @ bb
            sse = ((te.g_top.to_numpy() - pr_) ** 2).sum()
            if acc == 'b':
                sse_b += sse
            else:
                sse_f += sse
        sst += ((te.g_top - tr.g_top.mean()) ** 2).sum()
    return sse_b - sse_f, (sse_b - sse_f) / sse_b, (sse_b - sse_f) / sst


dsse, dsse_rel, dsse_r2 = loco(S)
bl = []
grp_idx = [np.flatnonzero(S.draft_year.to_numpy() == c) for c in sorted(S.draft_year.unique())]
for _ in range(2000):
    ii = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in grp_idx])
    bl.append(loco(S.iloc[ii]))
bl = np.array(bl)
say(f'  LOCO (leave one draft class out): dSSE = {dsse:+.3f} (yd/s)^2 = {100 * dsse_rel:+.1f}% of base SSE '
    f'[{100 * np.percentile(bl[:, 1], 2.5):+.1f}, {100 * np.percentile(bl[:, 1], 97.5):+.1f}]; '
    f'as out-of-sample dR2 {dsse_r2:+.3f} [{np.percentile(bl[:, 2], 2.5):+.3f}, {np.percentile(bl[:, 2], 97.5):+.3f}] '
    f'(2,000 class-stratified bootstraps)')

say('\n  Control sets on a COMMON n (all of tracked-40 peak, 10-yd split, height, pick present):')
CT = {'+ tracked-40 peak': ['c_top'], '+ 10-yd split': ['ten_yd_split'], '+ height': ['combine_height'],
      '+ log pick': ['log_pick']}
Cm = S.dropna(subset=['c_top', 'ten_yd_split', 'combine_height', 'log_pick'])
row('Controls (common n)', f'Forty + weight (common n)', zfit(Cm, 'go', 'g_top', BASE))
for k, v in CT.items():
    row('Controls (common n)', k, zfit(Cm, 'go', 'g_top', BASE + v))
row('Controls (common n)', 'All four added', zfit(Cm, 'go', 'g_top', BASE + sum(CT.values(), [])))
row('Controls (common n)', 'Drafted only (forty + weight)', zfit(S[S.drafted], 'go', 'g_top', BASE))

say('\n  By draft class (forty + weight):')
for c in sorted(S.draft_year.unique()):
    row('Draft class', f'Class {c}', zfit(S[S.draft_year == c], 'go', 'g_top', BASE))
for c in sorted(S.draft_year.unique()):
    row('Draft class', f'Without class {c}', zfit(S[S.draft_year != c], 'go', 'g_top', BASE))

say('\n  Opportunity-neutral outcomes (same predictor set; plays per game added as a control):')
for y, lab in (('g_route_p90', 'p90 route top speed, all routes'), ('g_nocatch_p90', 'p90, no-catch routes'),
               ('g_go90', 'p90, GO routes only')):
    row('Opportunity-neutral', lab, zfit(W, 'go', y, BASE))
    row('Opportunity-neutral', lab + ' | plays/game', zfit(W, 'go', y, BASE + ['plays_pg']))
row('Opportunity-neutral', 'g_top | plays/game', zfit(W, 'go', 'g_top', BASE + ['plays_pg']))
pd.DataFrame(FOREST).to_csv(OUT + 'robustness.csv', index=False)

# provenance
sm_ = pd.read_csv('analysis/agents/audit/signal_map_full.csv')
tests = sm_[sm_.transfer_r.notna()].copy()
g = tests[(tests.drill == 'WR:GO_ROUTE_RIGHT') & (tests.measure == 'peak_speed')].iloc[0]
say(f'\n  PROVENANCE: selected post hoc from the audit signal map: {len(tests)} drill-measure -> game tests, '
    f'{(tests.transfer_q < .05).sum()} with BH q < .05. WR go-route peak speed: r {g.transfer_r:.2f} (n {int(g.n_transfer)}), '
    f'q {g.transfer_q:.3f}, rank {int((tests.transfer_p < g.transfer_p).sum()) + 1}-tied by p; median test r '
    f'{tests.transfer_r.median():+.2f}. The audit sample (n {int(g.n_transfer)}) used a different game filter '
    f'from this frozen WR sample (n {len(S)}); the p-values above are not corrected for that selection.')

# =====================================================================================================  #4 reliability
say('\n' + '=' * 100); say('#4  RELIABILITY BOUND'); say('=' * 100)
two = GO[GO.att <= 2].pivot(index='nfl_id', columns='att', values='peak').dropna()
r2 = np.corrcoef(two[1], two[2])[0, 1]
from scipy import stats
zf = np.arctanh(r2); se = 1 / np.sqrt(len(two) - 3)
say(f'  Test-retest, WRs with two go reps: n={len(two)}, r = {r2:.2f} '
    f'(Fisher 95% CI {np.tanh(zf - 1.96 * se):.2f} to {np.tanh(zf + 1.96 * se):.2f}); '
    f'mean rep diff {np.mean(two[2] - two[1]):+.2f} yd/s')
say('  Straight-stem medians by drill (stem length yd / stem top yd/s / share with a break):')
desc = A.groupby('drill').agg(stem_len=('stem_len', 'median'), stem_top=('stem_top', 'median'),
                              brk=('has_break', 'mean'), n=('nfl_id', 'nunique'))
for d_, r_ in desc.iterrows():
    say(f'    {d_:26s} {r_.stem_len:5.1f}  {r_.stem_top:5.2f}  {r_.brk:.2f}  n={r_.n}')
say(f'  Pre-specified forms rule (route drills with a break, median stem >= 15 yd): {FORMS_RULE}')

# game-side reliability: odd/even game split of the per-game max
pgm = G.groupby(['nfl_id', 'game_id']).top.max().reset_index().sort_values(['nfl_id', 'game_id'])
pgm['h'] = pgm.groupby('nfl_id').cumcount() % 2
hh = pgm.groupby(['nfl_id', 'h']).top.mean().unstack()
hh = hh[(pg['size'].reindex(hh.index) >= 10)].dropna()
rg = np.corrcoef(hh[0], hh[1])[0, 1]; rel_game = 2 * rg / (1 + rg)
say(f'  Game g_top reliability (odd/even games, Spearman-Brown, >= 10 games): {rel_game:.2f} (n={len(hh)})')

Wr = W.copy()


def rel_block(d, forms):
    """Parallel-forms reliability of one go rep = mean r(go, form); congeneric triad for two forms."""
    rs = [d[['go', 'stem_' + f]].dropna().corr().iloc[0, 1] for f in forms]
    rel = float(np.mean(rs))
    out = dict(rel=rel, rs=rs)
    if len(forms) == 2:
        rab = d[['stem_' + forms[0], 'stem_' + forms[1]]].dropna().corr().iloc[0, 1]
        out['triad'] = rs[0] * rs[1] / rab if rab > 0 else np.nan
        out['r_forms'] = rab
    dd = d.dropna(subset=['go', 'g_top'] + BASE)
    out['r_raw'] = dd[['go', 'g_top']].corr().iloc[0, 1]
    out['r_part'] = pcorr(dd, 'go', 'g_top', BASE)
    with np.errstate(invalid='ignore', divide='ignore'):
        out['dis_raw'] = out['r_raw'] / np.sqrt(rel * rel_game) if rel > 0 else np.nan
        out['dis_part'] = out['r_part'] / np.sqrt(rel * rel_game) if rel > 0 else np.nan
        out['R75'] = 3 * (1 - rel) / rel if rel > 0 else np.inf
    return out


REL = []
sets = {'POST_CORNER_RIGHT + COMEBACK (verdict)': ['POST_CORNER_ROUTE_RIGHT', 'COMEBACK_ROUTE_RIGHT'],
        'Rule-based forms ' + '+'.join(f.split('_')[0] for f in FORMS_RULE): FORMS_RULE}
for f in FORMS_RULE + ['POST_CORNER_ROUTE_RIGHT', 'COMEBACK_ROUTE_RIGHT']:
    sets.setdefault(f, [f])
Wi = Wr.reset_index()
for name, forms in sets.items():
    o = rel_block(Wi, forms)
    B_ = [rel_block(Wi.iloc[rng.integers(0, len(Wi), len(Wi))], forms) for _ in range(2000)]
    ci = lambda k: np.nanpercentile([b[k] for b in B_], [2.5, 97.5])
    rec = dict(forms=name, rel=o['rel'], rel_lo=ci('rel')[0], rel_hi=ci('rel')[1], dis_raw=o['dis_raw'],
               dis_raw_lo=ci('dis_raw')[0], dis_raw_hi=ci('dis_raw')[1], dis_partial=o['dis_part'],
               dis_part_lo=ci('dis_part')[0], dis_part_hi=ci('dis_part')[1], R75=o['R75'],
               R75_lo=ci('R75')[0], R75_hi=ci('R75')[1], r_raw=o['r_raw'], r_partial=o['r_part'],
               triad=o.get('triad', np.nan), r_between_forms=o.get('r_forms', np.nan))
    REL.append(rec)
    say(f'  {name:42s} r(go,form)={",".join(f"{x:.2f}" for x in o["rs"])}  rel={rec["rel"]:.2f} '
        f'[{rec["rel_lo"]:.2f},{rec["rel_hi"]:.2f}]  disattenuated r {rec["dis_raw"]:.2f} '
        f'[{rec["dis_raw_lo"]:.2f},{rec["dis_raw_hi"]:.2f}] (raw {o["r_raw"]:.2f}); partial {rec["dis_partial"]:.2f} '
        f'[{rec["dis_part_lo"]:.2f},{rec["dis_part_hi"]:.2f}] (obs {o["r_part"]:.2f});  R75={rec["R75"]:.1f} '
        f'[{rec["R75_lo"]:.1f},{rec["R75_hi"]:.1f}]' + (f'  triad={rec["triad"]:.2f} (r forms {rec["r_between_forms"]:.2f})'
                                                     if len(forms) == 2 else ''))
rr = 3 * (1 - r2) / r2
REL.append(dict(forms=f'Test-retest, two go reps (n={len(two)})', rel=r2, R75=rr,
                dis_raw=REL[0]['r_raw'] / np.sqrt(r2 * rel_game), dis_partial=REL[0]['r_partial'] / np.sqrt(r2 * rel_game)))
say(f'  Test-retest bound: rel {r2:.2f} -> R75 {rr:.2f} reps; disattenuated raw r '
    f'{REL[-1]["dis_raw"]:.2f}, partial {REL[-1]["dis_partial"]:.2f}')
pd.DataFrame(REL).to_csv(OUT + 'reliability.csv', index=False)

# =====================================================================================================  #5 PSOE
say('\n' + '=' * 100); say('#5  SHRUNK PSOE (empirical Bayes) + animation cases'); say('=' * 100)
rpg = RT.groupby(['nfl_id', 'game_id']).top.agg(['max', 'size'])
gr = rpg[rpg['size'] >= MIN_ROUTES].rename(columns={'max': 'rt'})['rt'].reset_index()   # opportunity floor per game
st = gr.groupby('nfl_id').rt.agg(['mean', 'size', 'var'])
Q = W[['display_name', 'draft_year', 'draft_overall_pick', 'forty', 'combine_weight', 'go', 'c_top',
       'career_offensive_snaps', 'go_event_id', 'n_go']].join(st.rename(columns={'mean': 'route_top', 'size': 'games'}),
                                                              how='inner').dropna(subset=BASE)
fitset = Q[Q.games >= 5]
mod = sm.OLS(fitset.route_top, sm.add_constant(fitset[BASE])).fit()
Q['expected'] = mod.predict(sm.add_constant(Q[BASE]))
Q['psoe_raw'] = Q.route_top - Q.expected
s2w = (st.loc[Q.index, 'var'] * (st.loc[Q.index, 'size'] - 1)).sum() / (st.loc[Q.index, 'size'] - 1).sum()
Q['se2'] = s2w / Q.games
tau2 = max(Q.loc[Q.games >= 5, 'psoe_raw'].var() - Q.loc[Q.games >= 5, 'se2'].mean(), 1e-4)
Q['shrink'] = tau2 / (tau2 + Q.se2)
Q['psoe'] = Q.shrink * Q.psoe_raw
Q['psoe_sd'] = np.sqrt(tau2 * Q.se2 / (tau2 + Q.se2))
Q['lo80'], Q['hi80'] = Q.psoe - 1.2816 * Q.psoe_sd, Q.psoe + 1.2816 * Q.psoe_sd
say(f'  Expected route top speed = {mod.params.const:.2f} {mod.params.forty:+.2f}*forty {mod.params.combine_weight:+.4f}*weight '
    f'(fit on {len(fitset)} WRs with >= 5 games, R2 {mod.rsquared:.2f})')
say(f'  within-player game SD {np.sqrt(s2w):.2f} yd/s; between-player SD (tau) {np.sqrt(tau2):.2f} yd/s; '
    f'{len(Q)} WRs ranked')
dd = Q.dropna(subset=['go', 'psoe'])
say(f'  r(Go-Route Speed, shrunk PSOE) = {dd[["go", "psoe"]].corr().iloc[0, 1]:+.2f} (n={len(dd)})')
Q = Q.sort_values('psoe', ascending=False)
Q.drop(columns=['se2']).rename(columns={'display_name': 'player', 'combine_weight': 'weight', 'go': 'go_route_speed',
                                         'c_top': 'tracked40_peak', 'draft_overall_pick': 'pick',
                                         'route_top': 'game_route_top_mean'}).round(3).to_csv(OUT + 'psoe_leaderboard.csv')
L = Q[Q.go.notna() & (Q.games >= MIN_GAMES_TABLE)]
show = pd.concat([L.head(10), L.tail(5)])
say(show[['display_name', 'draft_year', 'forty', 'go', 'draft_overall_pick', 'career_offensive_snaps', 'games', 'psoe_raw',
          'psoe', 'lo80', 'hi80']].round(2).to_string())

# animation cases: near-equal forty, divergent go-route speed, many games
C_ = W[W.go.notna() & W.forty.notna() & (W.n_games >= 30) & (W.n_go >= 10)]
best = None
for i in C_.index:
    for j in C_.index:
        if i < j and abs(C_.forty[i] - C_.forty[j]) <= 0.02:
            dg = abs(C_.go[i] - C_.go[j])
            if best is None or dg > best[0]:
                best = (dg, i, j)
_, i, j = best
fast, slow = (i, j) if C_.go[i] > C_.go[j] else (j, i)
cases = []
for pid in (fast, slow):
    g_ = GOg[GOg.nfl_id == pid].copy()
    med = g_.top.median()
    rep = g_.iloc[(g_.top - med).abs().argsort().iloc[0]]
    r_ = W.loc[pid]
    cases.append(dict(nfl_id=int(pid), name=r_.display_name, draft_year=int(r_.draft_year), forty=float(r_.forty),
                      weight=float(r_.combine_weight), go_route_speed=round(float(r_.go), 3),
                      tracked40_peak=None if pd.isna(r_.c_top) else round(float(r_.c_top), 3),
                      g_top=round(float(r_.g_top), 3), n_games=int(r_.n_games), n_go_routes=int(r_.n_go),
                      psoe_shrunk=round(float(Q.psoe.get(pid, np.nan)), 3),
                      combine_go_event_id=str(r_.go_event_id),
                      game_go_play=dict(game_id=int(rep.game_id), play_id=int(rep.play_id),
                                        top_speed=round(float(rep.top), 3), player_median_go_top=round(float(med), 3)),
                      ghost_speed_forty_expected=round(float(Q.expected.get(pid, np.nan)), 3)))
json.dump(dict(rule='WRs with >=30 games and >=10 GO routes; |forty diff| <= 0.02 s; maximise go-route speed gap. '
                    'Representative play = regular-season GO route whose top speed is closest to the player\'s median '
                    'GO-route top speed. Combine rep = his fastest GO_ROUTE_RIGHT attempt.',
               cases=cases), open(OUT + 'animation_cases.json', 'w'), indent=2)
for c in cases:
    say(f'  Animation case: {c["name"]} ({c["nfl_id"]}) forty {c["forty"]:.2f}, go {c["go_route_speed"]:.2f}, '
        f'g_top {c["g_top"]:.2f}, games {c["n_games"]}; Combine {c["combine_go_event_id"]}; '
        f'GO play {c["game_go_play"]["game_id"]}/{c["game_go_play"]["play_id"]}')
W.to_parquet(OUT + 'wr_goroute.parquet')

# =====================================================================================================  figures
def foot(fig, extra=''):
    fig.text(0.01, 0.01, SRC + (' | ' + extra if extra else ''), fontsize=10, color=DGREY, ha='left', va='bottom')


# 1. speed ladder
Ld = W.dropna(subset=['c_top', 'go', 'g_top'])
m = Ld[['c_top', 'go', 'g_top']].mean()
fig, ax = plt.subplots(figsize=(9, 6.5))
for _, r_ in Ld.iterrows():
    ax.plot([0, 1, 2], r_[['c_top', 'go', 'g_top']], color=LGREY, lw=1, zorder=1)
for pid, col in ((fast, BLUE), (slow, ORANGE)):
    r_ = W.loc[pid]
    if pd.notna(r_.c_top):
        ax.plot([0, 1, 2], r_[['c_top', 'go', 'g_top']], color=col, lw=2.5, marker='o', ms=8, zorder=3)
        ax.text(2.06, r_.g_top, f'{r_.display_name} ({r_.forty:.2f} forty)', color=DGREY, va='center', fontsize=12)
ax.plot([0, 1, 2], m, color='black', lw=3.5, marker='o', ms=10, zorder=4)
for k, v in enumerate(m):
    ax.text(k - 0.07, v - 0.08, f'{v:.1f}', ha='right', va='top', fontsize=15, fontweight='bold')
ax.set_xticks([0, 1, 2], ['40-yard dash\n(tracked peak)', 'Combine go route\n(peak)', 'NFL games\n(mean per-game max)'])
ax.set_xlim(-0.3, 2.9); ax.set_ylabel('Top speed (yd/s)')
ax.set_title(f'WRs lose {m.c_top - m.go:.1f} yd/s from the 40 to the go route,\nand {m.go - m.g_top:.1f} more in games '
             f'(n={len(Ld)})', loc='left')
ax.text(2.06, m.g_top - 0.25, 'Mean (black)', fontsize=12, color='black')
foot(fig, 'grey = individual WRs; coloured = animation pair (equal forty)')
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT + 'fig_speed_ladder.png', dpi=200); plt.close(fig)

# 2. added-variable plot
Xc = sm.add_constant(S[BASE])
rx = S.go - sm.OLS(S.go, Xc).fit().fittedvalues
ry = S.g_top - sm.OLS(S.g_top, Xc).fit().fittedvalues
fig, ax = plt.subplots(figsize=(8.5, 6.5))
ax.axhline(0, color=LGREY, lw=1); ax.axvline(0, color=LGREY, lw=1)
ax.scatter(rx, ry, s=60, color=BLUE, alpha=.8, edgecolor='white', lw=.8, zorder=3)
sl = np.polyfit(rx, ry, 1); xs_ = np.linspace(rx.min(), rx.max(), 50)
ax.plot(xs_, np.polyval(sl, xs_), color=ORANGE, lw=2.5, zorder=4)
for pid in (fast, slow):
    if pid in S.index:
        ax.annotate(W.display_name[pid], (rx[pid], ry[pid]), xytext=(6, 6), textcoords='offset points', fontsize=11,
                    color=DGREY)
ax.set_xlabel('Go-Route Speed beyond forty + weight (yd/s)')
ax.set_ylabel('Game top speed beyond forty + weight (yd/s)')
ax.set_title(f'Faster-than-their-40 go routes mean faster game speed\npartial r {prim["pr"]:+.2f} '
             f'[{pr_lo:+.2f}, {pr_hi:+.2f}], slope {sl[0]:.2f}, n={len(S)}', loc='left')
foot(fig, f'HC3 p {prim["p"]:.3f}; permutation p {p_perm:.3f}; drill selected post hoc from 215 tests (q .036)')
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT + 'fig_added_variable.png', dpi=200); plt.close(fig)

# 3. robustness forest
F = pd.DataFrame(FOREST)
fig, ax = plt.subplots(figsize=(10, 0.42 * len(F) + 2.2))
yy_, labels, sec_prev = [], [], None
ypos = 0
for _, r_ in F.iterrows():
    if r_.section != sec_prev:
        ypos += 0.6; ax.text(-0.95, -ypos, r_.section, fontweight='bold', fontsize=13, va='center'); ypos += 0.9
        sec_prev = r_.section
    col = BLUE if r_.primary else (ORANGE if r_.lo <= 0 else DGREY)
    ax.plot([r_.lo, r_.hi], [-ypos, -ypos], color=col, lw=2.5)
    ax.plot(r_.beta, -ypos, 'o', color=col, ms=8 if not r_.primary else 11)
    ax.text(-0.9, -ypos, f'{r_.label}', va='center', fontsize=11.5)
    ax.text(1.45, -ypos, f'{r_.beta:+.2f}  n={r_.n}', va='center', fontsize=11, color=DGREY)
    ypos += 1
ax.axvline(0, color='black', lw=1); ax.axvline(prim['beta'], color=BLUE, lw=1, ls=':')
ax.set_xlim(-0.95, 1.8); ax.set_ylim(-ypos, 0.2); ax.set_yticks([])
ax.spines['left'].set_visible(False)
ax.set_xticks([-0.5, 0, 0.5, 1.0])
ax.set_xlabel('Standardised beta of Go-Route Speed (95% CI, HC3)')
nfail = int((F.lo <= 0).sum())
ax.set_title(f'Go-Route Speed beats forty + weight in {len(F) - nfail} of {len(F)} specifications;\n'
             f'single classes and the no-2025 sample are the weak spots', loc='left')
foot(fig, 'orange = CI includes 0; blue = frozen primary')
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(OUT + 'fig_robustness_forest.png', dpi=200); plt.close(fig)

# 4. PSOE table figure
T = show.copy()
cells = [[r_.display_name, str(int(r_.draft_year)), f'{r_.psoe:+.2f}', f'[{r_.lo80:+.2f}, {r_.hi80:+.2f}]',
          f'{r_.go:.2f}', f'{r_.forty:.2f}', 'UDFA' if pd.isna(r_.draft_overall_pick) else str(int(r_.draft_overall_pick)),
          f'{int(r_.career_offensive_snaps):,}' if pd.notna(r_.career_offensive_snaps) else '-', str(int(r_.games))]
         for _, r_ in T.iterrows()]
cols = ['WR', 'Class', 'PSOE', '80% interval', 'Go-Route\nSpeed', 'Forty', 'Pick', 'Career\nsnaps', 'Games']
fig, ax = plt.subplots(figsize=(13, 8.2)); ax.axis('off')
tb = ax.table(cellText=cells[:10] + [['...'] + [''] * 8] + cells[10:], colLabels=cols, loc='center', cellLoc='center')
tb.auto_set_font_size(False); tb.set_fontsize(12.5); tb.scale(1, 1.75)
for (r_, c_), cell in tb.get_celld().items():
    cell.set_edgecolor('white')
    if r_ == 0:
        cell.set_facecolor(DGREY); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
        cell.set_height(cell.get_height() * 1.4)
    elif r_ <= 10:
        cell.set_facecolor('#E6F1F8' if r_ % 2 else 'white')
    elif r_ >= 12:
        cell.set_facecolor('#FBEBE1' if r_ % 2 else 'white')
    if c_ == 0:
        cell.set_width(cell.get_width() * 1.6)
    if c_ == 0 and r_ > 0:
        cell.get_text().set_ha('left'); cell._loc = 'left'
ax.set_title('Play Speed over Expected: top 10 and bottom 5 WRs\n(shrunk game route speed minus the forty + weight '
             'prediction, yd/s)', loc='left', fontsize=16)
foot(fig, f'Empirical-Bayes shrinkage, 80% intervals; games with >= {MIN_ROUTES} routes; WRs with a Combine go rep and >= {MIN_GAMES_TABLE} such games (n={len(L)}).'
          '\nPSOE does not predict receiving production.')
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT + 'fig_psoe_table.png', dpi=200); plt.close(fig)
say('\nWrote: results.txt, robustness.csv, reliability.csv, psoe_leaderboard.csv, animation_cases.json, wr_goroute.parquet, '
    '4 figures, cache/wr_game_player_play.parquet')
