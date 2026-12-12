"""Revision 2, fix 3: is Combine Go-Route Speed a ball-timing artefact?

The Combine go route is a thrown-ball drill. Peak speed could depend on throw timing and on whether the WR throttles
down to track the ball. This script:
  1. For every GO_ROUTE_RIGHT rep: where (yards along the path) and when the peak happens.
  2. For 2025 reps (the only class with BALL tracking in the go route): release frame, ball-arrival frame, whether the
     ball was caught, where the peak falls relative to release / arrival, and how much speed is lost before arrival.
  3. Ball-independent 'stem' versions of Go-Route Speed for all classes: the max speed within the first N yards of the
     path (N = 20, 25, and the 2025 median release distance). Each replaces Go-Route Speed in the frozen model
     z(g_top) ~ z(go) + z(forty) + z(weight), HC3, Freedman-Lane permutation (10,000), same 63 WRs where available.
  4. 2025: the frozen-model sample split by whether the WR's best rep was caught (descriptive; n is tiny).
Regular-season outcome g_top comes from the notebook state (r2_cache/state.pkl, built by r2_state_dump.py).
Usage (project root): .venv/Scripts/python.exe analysis/final/revise/r2_drill_confound.py
"""
import pickle, json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

OUT = 'analysis/final/revise/'
st = pickle.load(open(OUT + 'r2_cache/state.pkl', 'rb'))
W, S, BASE = st['W'], st['S'], st['BASE']

ct = pd.read_csv('data/nfl-big-data-bowl-2027/combine_tracking.csv',
                 usecols=['draft_year', 'event_id', 'nfl_id', 'entity_type', 'time', 'drill_name', 'x', 'y', 's'])
ct = ct[ct.drill_name == 'GO_ROUTE_RIGHT'].sort_values(['event_id', 'time'])


def sm3(v):
    return pd.Series(v).rolling(3, center=True, min_periods=1).mean().to_numpy()


rows = []
for ev, d in ct.groupby('event_id', sort=False):
    p = d[d.entity_type == 'PLAYER']
    if p.empty: continue
    pid = int(p.nfl_id.iloc[0]); yr = int(p.draft_year.iloc[0])
    s3 = sm3(p.s.to_numpy(float))
    if s3.max() > 12.5 or (s3 > 0.5).sum() < 11: continue       # same rules as the notebook
    mv = np.flatnonzero(s3 > 0.5); a, b = mv[0], mv[-1]
    xs, ys = sm3(p.x.to_numpy(float)), sm3(p.y.to_numpy(float))
    cum = np.zeros(len(s3)); cum[a + 1:] = np.cumsum(np.hypot(np.diff(xs[a:]), np.diff(ys[a:])))
    k = a + int(np.argmax(s3[a:b + 1]))
    r = dict(event_id=ev, nfl_id=pid, year=yr, t0=p.time.iloc[0], peak=s3[a:b + 1].max(), d_peak=cum[k],
             t_peak=(k - a) / 10, d_end=cum[b], t_end=(b - a) / 10)
    for N in (15, 20, 25, 30):
        j = np.flatnonzero(cum[a:b + 1] <= N)
        r[f'cap{N}'] = s3[a:a + j[-1] + 1].max() if len(j) and cum[b] >= N else np.nan
    bl = d[d.entity_type == 'BALL']
    if len(bl):
        m = p[['time', 'x', 'y']].merge(bl[['time', 'x', 'y', 's']], on='time', suffixes=('', '_b'), how='left')
        bs = sm3(m.s.to_numpy(float)); dist = np.hypot(m.x - m.x_b, m.y - m.y_b).to_numpy()
        rel = np.flatnonzero(bs > 12)                              # ball in flight (thrown) -- QB carry is < 5 yd/s
        if len(rel):
            r0 = rel[0]
            arr_ = np.flatnonzero((np.arange(len(dist)) > r0) & (dist < 1.5))
            if len(arr_):
                ar = arr_[0]
                r.update(has_ball=True, d_release=cum[r0], t_release=(r0 - a) / 10, d_arrival=cum[ar],
                         t_arrival=(ar - a) / 10, s_arrival=s3[ar], pre_release_peak=s3[a:r0 + 1].max(),
                         pre_arrival_peak=s3[a:ar + 1].max(), peak_before_arrival=float(k <= ar),
                         peak_before_release=float(k <= r0), min_dist=float(np.nanmin(dist[r0:])),
                         caught=float(max((len(x) for x in ''.join('1' if v < 0.75 else '0' for v in dist[r0:]).split('0')), default=0) >= 5))
    rows.append(r)
R = pd.DataFrame(rows)
R['att'] = R.sort_values('t0').groupby('nfl_id').cumcount() + 1
R.to_csv(OUT + 'r2_go_reps.csv', index=False)

lines = []
P = lambda s='': (print(s), lines.append(s))
P('# r2_drill_confound: is Go-Route Speed a ball-timing artefact? (Combine GO_ROUTE_RIGHT reps)')
best = R.loc[R.groupby('nfl_id').peak.idxmax()].set_index('nfl_id')
inS = best.index.isin(S.index)
P(f'Reps kept: {len(R)} ({R.nfl_id.nunique()} WRs); best reps of the {inS.sum()} model WRs:')
bS = best[inS]
P(f'  distance from first step to peak: median {bS.d_peak.median():.1f} yd (IQR {bS.d_peak.quantile(.25):.1f}-'
  f'{bS.d_peak.quantile(.75):.1f}); time to peak median {bS.t_peak.median():.1f} s; rep length median {bS.d_end.median():.1f} yd')
P(f'  share of best reps whose peak comes in the first 30 yd: {np.mean(bS.d_peak <= 30):.0%}; first 25 yd: '
  f'{np.mean(bS.d_peak <= 25):.0%}')

Bt = R[R.has_ball.fillna(False).astype(bool)].copy(); Bt['caught'] = Bt.caught.astype(bool)
P(f'\nBall-tracked reps (2025 only): {len(Bt)} reps by {Bt.nfl_id.nunique()} WRs; caught {int(Bt.caught.sum())}, '
  f'not caught {int((~Bt.caught.astype(bool)).sum())}')
P(f'  ball released at median {Bt.d_release.median():.1f} yd of the route (IQR {Bt.d_release.quantile(.25):.1f}-'
  f'{Bt.d_release.quantile(.75):.1f}), {Bt.t_release.median():.1f} s after the first step; arrives at median '
  f'{Bt.d_arrival.median():.1f} yd, {Bt.t_arrival.median():.1f} s')
P(f'  peak comes before ball arrival in {Bt.peak_before_arrival.mean():.0%} of reps ({int(Bt.peak_before_arrival.sum())}/'
  f'{len(Bt)}), median {np.median(Bt.t_arrival - Bt.t_peak):.1f} s before; before the release in '
  f'{Bt.peak_before_release.mean():.0%}')
P(f'  speed lost between peak and arrival: median {np.median(Bt.peak - Bt.s_arrival):.2f} yd/s')
P(f'  peak, caught vs not caught reps: median {Bt[Bt.caught.astype(bool)].peak.median():.2f} vs '
  f'{Bt[~Bt.caught.astype(bool)].peak.median():.2f} yd/s; Mann-Whitney p '
  f'{stats.mannwhitneyu(Bt[Bt.caught.astype(bool)].peak, Bt[~Bt.caught.astype(bool)].peak).pvalue:.2f}')
P(f'  r(peak, pre-release peak) = {Bt[["peak", "pre_release_peak"]].corr().iloc[0, 1]:.2f}; r(peak, release distance) = '
  f'{Bt[["peak", "d_release"]].corr().iloc[0, 1]:+.2f}; r(peak, arrival time) = {Bt[["peak", "t_arrival"]].corr().iloc[0, 1]:+.2f}')
rel_med = float(Bt.d_release.median())

# stem-only versions for every class, capped before the typical release point
NR = int(np.floor(rel_med))
caps = {}
for N in (15, 20, 25, 30):
    caps[N] = R.groupby('nfl_id')[f'cap{N}'].max()


def fl(Sx, xcol, nperm=10_000, seed=2027):
    Sx = Sx.dropna(subset=[xcol, 'g_top'] + BASE).sort_index()
    B = sm.add_constant(pd.DataFrame({c: (Sx[c] - Sx[c].mean()) / Sx[c].std() for c in BASE}, index=Sx.index))
    X = B.copy(); X.insert(1, xcol, (Sx[xcol] - Sx[xcol].mean()) / Sx[xcol].std())
    y = (Sx.g_top - Sx.g_top.mean()) / Sx.g_top.std()
    f = sm.OLS(y, X).fit(cov_type='HC3', use_t=True); lo, hi = f.conf_int().loc[xcol]
    red = sm.OLS(y, B).fit(); fit_, res_ = red.fittedvalues.to_numpy(), red.resid.to_numpy()
    Xn = X.to_numpy(); A_ = np.linalg.inv(Xn.T @ Xn) @ Xn.T; h = np.einsum('ij,ji->i', Xn, A_)
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(nperm):
        yp = fit_ + rng.permutation(res_); bb = A_ @ yp; e = yp - Xn @ bb
        cnt += abs(bb[1] / np.sqrt(((A_[1] ** 2) * e ** 2 / (1 - h) ** 2).sum())) >= abs(f.tvalues[xcol])
    return dict(n=len(Sx), beta=f.params[xcol], lo=lo, hi=hi, p=f.pvalues[xcol], p_perm=(cnt + 1) / (nperm + 1))


fmt = lambda o: f"beta {o['beta']:+.3f} [{o['lo']:+.3f}, {o['hi']:+.3f}], p(HC3) {o['p']:.4f}, perm p {o['p_perm']:.4f}, n {o['n']}"
SX = S.copy()
for N in (15, 20, 25, 30):
    SX[f'cap{N}'] = caps[N]
SX['go_check'] = best.peak
assert np.allclose(SX.go_check, SX.go), 'best-rep peak must equal the notebook Go-Route Speed'
RES = {}
P('\nFrozen model with Go-Route Speed replaced by a stem-only version (max speed in the first N yd of the path):')
RES['frozen'] = fl(SX, 'go'); P(f'  {"frozen (full-rep peak)":34s} {fmt(RES["frozen"])}')
for N in (15, 20, 25, 30):
    RES[f'cap{N}'] = fl(SX, f'cap{N}')
    P(f'  {"first " + str(N) + " yd":34s} {fmt(RES[f"cap{N}"])};  r with full peak '
      f'{SX[["go", f"cap{N}"]].dropna().corr().iloc[0, 1]:.2f}')
P(f'  (2025 median release point: {rel_med:.1f} yd, so the first-{NR} yd version ends before a typical throw)')

# catch status of the best rep (2025 model WRs only; descriptive)
b25 = best[inS & (best.year == 2025)]
if 'caught' in b25:
    P(f'\n2025 model WRs: best rep caught {int(b25.caught.fillna(False).astype(bool).sum())} of {len(b25)} '
      f'(ball-tracked {int(b25.has_ball.fillna(False).astype(bool).sum())}).')
    s25 = SX[SX.draft_year == 2025].join(b25[['caught']])
    for lab, kk in (('best rep caught', s25.caught == True), ('best rep not caught', s25.caught == False)):
        dd = s25[kk]
        if len(dd) >= 4:
            m_ = sm.OLS(dd.g_top, sm.add_constant(dd[['go'] + BASE])).fit()
            P(f'  {lab}: n {len(dd)}, raw slope {m_.params.go:+.2f} yd/s per yd/s (frozen-sample raw slope '
              f'{sm.OLS(SX.g_top, sm.add_constant(SX[["go"] + BASE])).fit().params.go:+.2f})')
    # all 2025 reps with a ball: use the best NON-caught and best caught rep where available
    Bc = Bt[Bt.nfl_id.isin(S.index)]
    P(f'  2025 model WRs with a ball-tracked rep: {Bc.nfl_id.nunique()}')

json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in RES.items()} | {
    'n_reps': int(len(R)), 'ball_reps': int(len(Bt)), 'ball_wrs': int(Bt.nfl_id.nunique()),
    'caught': int(Bt.caught.astype(bool).sum()), 'release_d_med': rel_med,
    'arrival_d_med': float(Bt.d_arrival.median()), 'peak_before_arrival_share': float(Bt.peak_before_arrival.mean()),
    'peak_before_arrival_s_med': float(np.median(Bt.t_arrival - Bt.t_peak)),
    'peak_before_release_share': float(Bt.peak_before_release.mean()),
    'speed_lost_peak_to_arrival_med': float(np.median(Bt.peak - Bt.s_arrival)),
    'best_d_peak_med': float(bS.d_peak.median()), 'best_d_peak_le30_share': float(np.mean(bS.d_peak <= 30))},
    open(OUT + 'r2_drill_confound.json', 'w'), indent=1)
open(OUT + 'r2_drill_confound.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
