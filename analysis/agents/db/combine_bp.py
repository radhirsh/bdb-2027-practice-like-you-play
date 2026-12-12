"""Combine DB backpedal->transition (plant-and-drive) measures per attempt.

Drills: BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION (2 attempts/player) and BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL.
Break onset b = first frame where path heading leaves the backpedal line by >20 deg.
Plant p = frame of lowest tangential acceleration in [b-1.5 s, b+0.3 s] (the speed dip / plateau of the transition).
"""
import numpy as np, pandas as pd
HZ = 10
DR = {'BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION': 'bp45', 'BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL': 'bp90'}
c = pd.read_csv('data/nfl-big-data-bowl-2027/combine_tracking.csv')
c = c[c.drill_name.isin(DR) & (c.entity_type == 'PLAYER')].sort_values('time')

def sm(v, w=3):
    return pd.Series(v).rolling(w, center=True, min_periods=1).mean().to_numpy()

def angdiff(a, b):
    return (a - b + 180) % 360 - 180

def circmean(h):
    return np.degrees(np.angle(np.mean(np.exp(1j * np.radians(h)))))

def measure(d):
    x, y, s = sm(d.x.to_numpy()), sm(d.y.to_numpy()), sm(d.s.to_numpy())
    hd = np.degrees(np.arctan2(np.gradient(x), np.gradient(y)))
    acc = sm(np.gradient(s) * HZ)
    mv = np.flatnonzero(s > 1.0)
    if len(mv) == 0: return None
    st = mv[0]
    h0 = circmean(hd[st + 3:st + 9])
    br = np.flatnonzero((np.abs(angdiff(hd, h0)) > 20) & (np.arange(len(s)) > st + 8))
    if len(br) == 0: return None
    b = br[0]
    lo = max(b - 15, st + 6)
    if b + 4 > len(s) or lo >= b + 3: return None
    p = lo + int(np.argmin(acc[lo:b + 4]))
    if p + 11 > len(s): return None
    pk = st + int(np.argmax(s[st:p + 1]))
    v_bp = s[pk]
    up = np.flatnonzero(s[p:] >= v_bp + 0.5)
    h1 = circmean(hd[p + 10:p + 16]) if p + 16 <= len(s) else circmean(hd[p + 8:p + 11])
    sgn = np.sign(angdiff(h1, h0))
    return dict(bp_speed=v_bp, t_bp=(p - st) / HZ, plant_acc=acc[p], dip=v_bp - s[p:min(p + 6, len(s))].min(),
                reacc=acc[p:p + 11].max(), v05=s[p + 5], v10=s[p + 10], gain10=s[p + 10] - s[p],
                t_trans=(p + up[0] - pk) / HZ if len(up) else np.nan, turn=abs(angdiff(h1, h0)), side=sgn)

rows = []
for (ev, pid, dn), d in c.groupby(['event_id', 'nfl_id', 'drill_name']):
    m = measure(d)
    if m: rows.append(dict(event_id=ev, nfl_id=int(pid), drill=DR[dn], **m))
A = pd.DataFrame(rows)
print(len(A), 'attempts measured of', c.groupby('drill_name').event_id.nunique().sum())
print(A.drop(columns='event_id').groupby('drill').agg(['mean', 'std']).T.round(2).to_string())
A.to_parquet('analysis/agents/db/combine_bp_attempts.parquet')
