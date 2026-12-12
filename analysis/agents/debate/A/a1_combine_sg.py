"""A1: Re-measure Combine plant-and-drive with Savitzky-Golay smoothing; composite over all 3 attempts (2x45 + 90);
reliability (trial-to-trial, cross-drill, composite Spearman-Brown) for several variants."""
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
from scipy import stats
HZ = 10
DR = {'BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION': 'bp45', 'BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL': 'bp90'}
c = pd.read_csv('data/nfl-big-data-bowl-2027/combine_tracking.csv', usecols=['event_id', 'nfl_id', 'entity_type', 'time', 'drill_name', 'x', 'y', 's'])
c = c[c.drill_name.isin(DR) & (c.entity_type == 'PLAYER')].sort_values('time')
def angdiff(a, b): return (a - b + 180) % 360 - 180
def circmean(h): return np.degrees(np.angle(np.mean(np.exp(1j * np.radians(h)))))
def measure(d, W=7):
    if len(d) < W + 2: return None
    x, y = savgol_filter(d.x.to_numpy(), W, 2), savgol_filter(d.y.to_numpy(), W, 2)
    vx, vy = savgol_filter(d.x.to_numpy(), W, 2, deriv=1) * HZ, savgol_filter(d.y.to_numpy(), W, 2, deriv=1) * HZ
    sxy = np.hypot(vx, vy)                       # speed from positions (independent of device 's')
    s = savgol_filter(d.s.to_numpy(), W, 2)
    acc = savgol_filter(d.s.to_numpy(), W, 2, deriv=1) * HZ
    hd = np.degrees(np.arctan2(vx, vy))
    mv = np.flatnonzero(s > 1.0)
    if len(mv) == 0: return None
    st = mv[0]
    h0 = circmean(hd[st + 3:st + 9])
    br = np.flatnonzero((np.abs(angdiff(hd, h0)) > 20) & (np.arange(len(s)) > st + 8))
    if len(br) == 0: return None
    b = br[0]; lo = max(b - 15, st + 6)
    if b + 4 > len(s) or lo >= b + 3: return None
    p = lo + int(np.argmin(acc[lo:b + 4]))
    if p + 11 > len(s): return None
    v_bp = s[st:p + 1].max()
    h1 = circmean(hd[p + 8:p + 11])
    return dict(bp_speed=v_bp, turn=abs(angdiff(h1, h0)), v05=s[p + 5], v10=s[p + 10], v05xy=sxy[p + 5], v10xy=sxy[p + 10],
                vmean=s[p + 3:p + 11].mean(), dist10=np.hypot(x[p + 10] - x[p], y[p + 10] - y[p]))
rows = []
for (ev, pid, dn), d in c.groupby(['event_id', 'nfl_id', 'drill_name']):
    m = measure(d)
    if m: rows.append(dict(event_id=ev, nfl_id=int(pid), drill=DR[dn], **m))
A = pd.DataFrame(rows).sort_values(['nfl_id', 'drill', 'event_id'])
F = ['v05', 'v10', 'v05xy', 'v10xy', 'vmean', 'dist10']
# drive over expected within Combine: residual on backpedal speed + turn, within drill
import statsmodels.formula.api as smf
for f in F:
    A[f + '_z'] = A.groupby('drill')[f].transform(lambda v: (v - v.mean()) / v.std())
    A[f + '_oe'] = np.nan
    for dr, d in A.groupby('drill'):
        r = smf.ols(f'{f} ~ bp_speed + turn', d).fit().resid
        A.loc[d.index, f + '_oe'] = (r - r.mean()) / r.std()
A['drive_z'] = A[['v05_z', 'v10_z']].mean(axis=1)
A['drive_oe'] = A[['v05_oe', 'v10_oe']].mean(axis=1)
V = [f + '_z' for f in F] + [f + '_oe' for f in F] + ['drive_z', 'drive_oe']
A['k'] = A.groupby(['nfl_id', 'drill']).cumcount()
rows = []
for f in V:
    w = A[A.drill == 'bp45'].pivot_table(index='nfl_id', columns='k', values=f)
    w = w[[0, 1]].dropna(); r45 = stats.pearsonr(w[0], w[1])[0]
    m45 = A[A.drill == 'bp45'].groupby('nfl_id')[f].mean(); m90 = A[A.drill == 'bp90'].groupby('nfl_id')[f].mean()
    j = pd.concat([m45, m90], axis=1).dropna(); rx = stats.pearsonr(j.iloc[:, 0], j.iloc[:, 1])[0]
    # mean inter-attempt correlation across all 3 attempts -> Spearman-Brown for k=3
    a3 = pd.concat([w[0], w[1], m90], axis=1).dropna(); C = a3.corr().to_numpy(); rbar = C[np.triu_indices(3, 1)].mean()
    rows.append(dict(measure=f, n=len(w), r_45_trials=r45, r_45mean_vs_90=rx, rbar3=rbar, rel_composite3=3 * rbar / (1 + 2 * rbar)))
R = pd.DataFrame(rows).round(3); print(R.to_string(index=False))
R.to_csv('analysis/agents/debate/A/a1_combine_reliability.csv', index=False)
P = A.groupby('nfl_id')[V].mean().add_prefix('sg_')
P.to_parquet('analysis/agents/debate/A/a1_combine_players.parquet'); A.to_parquet('analysis/agents/debate/A/a1_combine_attempts.parquet')
print(len(A), len(P))
