"""Fixed, pre-specified movement measures for every Combine drill attempt (10 Hz).

Moving window = first to last frame with smoothed speed (centred 3-frame mean) > 0.5 yd/s.
  peak_speed  max smoothed speed in window (attempts with > 12.5 yd/s dropped as tracking errors)
  v05, v10    smoothed speed 0.5 s / 1.0 s after movement start
  peak_acc    max d(speed)/dt in window (central difference of smoothed speed, yd/s^2)
  peak_dec    max -d(speed)/dt in window
  duration    window length (s)  -- time to complete while moving
  mean_speed  mean smoothed speed in window
  n_turns     direction changes > 60 deg (heading of 3-frame displacement while speed > 1 yd/s;
              a turn is counted when heading departs > 60 deg from the anchor heading, anchor then resets)
  path_eff    straight-line start->end distance / path length
Output: analysis/agents/audit/combine_attempts.parquet
"""
import numpy as np
import pandas as pd

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/agents/audit/'
ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[ct.entity_type == 'PLAYER'].sort_values(['event_id', 'time'])


def turns(x, y, s3):
    hx = np.gradient(x); hy = np.gradient(y)
    ok = s3 > 1.0
    if ok.sum() < 3:
        return 0
    h = np.degrees(np.arctan2(hx[ok], hy[ok]))
    anchor, n = h[0], 0
    for a in h[1:]:
        d = abs((a - anchor + 180) % 360 - 180)
        if d > 60:
            n += 1; anchor = a
    return n


def measures(d):
    s = d.s.to_numpy(float); x = d.x.to_numpy(float); y = d.y.to_numpy(float)
    s3 = pd.Series(s).rolling(3, center=True, min_periods=1).mean().to_numpy()
    mv = np.flatnonzero(s3 > 0.5)
    if len(mv) < 11:
        return None
    a, b = mv[0], mv[-1]
    w = s3[a:b + 1]
    if w.max() > 12.5:
        return None
    acc = np.gradient(s3) * 10
    acc[np.abs(acc) > 15] = np.nan
    aw = acc[a:b + 1]
    xs = pd.Series(x).rolling(3, center=True, min_periods=1).mean().to_numpy()[a:b + 1]
    ys = pd.Series(y).rolling(3, center=True, min_periods=1).mean().to_numpy()[a:b + 1]
    path = np.hypot(np.diff(xs), np.diff(ys)).sum()
    return dict(peak_speed=w.max(), v05=w[5], v10=w[10], peak_acc=np.nanmax(aw), peak_dec=-np.nanmin(aw),
                duration=(b - a) / 10, mean_speed=w.mean(), n_turns=turns(xs, ys, w),
                path_eff=np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) / path if path > 0 else np.nan)


rows = []
for (ev, pid, dt, dn), d in ct.groupby(['event_id', 'nfl_id', 'drill_type', 'drill_name'], sort=False):
    m = measures(d)
    if m:
        rows.append(dict(event_id=ev, nfl_id=int(pid), drill_type=dt, drill_name=dn, t0=d.time.iloc[0], **m))
A = pd.DataFrame(rows)
A['drill'] = A.drill_type.str.replace('SKILL_DRILLS_', '') + ':' + A.drill_name
A['attempt_no'] = A.sort_values('t0').groupby(['nfl_id', 'drill']).cumcount() + 1
A.to_parquet(OUT + 'combine_attempts.parquet')
print(len(A), 'attempts kept of', ct.event_id.nunique(), '| drills', A.drill.nunique())
print(A.describe().T.round(2).to_string())
