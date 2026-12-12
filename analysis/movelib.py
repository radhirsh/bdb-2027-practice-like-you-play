"""Movement measures shared by the Combine and game pipelines (10 Hz tracking)."""
import numpy as np
import pandas as pd

HZ = 10


def smooth(v):
    return pd.Series(v).rolling(3, center=True, min_periods=1).mean().to_numpy()


def launch(s, start=None):
    """Speed 0.5/1.0/1.5 s after the start of movement, peak acceleration in the first 1.5 s."""
    s = smooth(s)
    if start is None:
        mv = np.flatnonzero(s > 0.5)
        if len(mv) == 0:
            return None
        start = mv[0]
    seg = s[start:]
    if len(seg) < 16:
        return None
    acc = np.gradient(seg) * HZ
    return dict(v05=seg[5], v10=seg[10], v15=seg[15], acc_peak=acc[:15].max())


def forty_profile(x, s):
    """Top speed, when it is reached, and how much is lost before the 40-yard line."""
    s = smooth(s)
    mv = np.flatnonzero(s > 0.5)
    if len(mv) == 0:
        return None
    st = mv[0]
    dist = np.abs(x - x[st])
    end = np.flatnonzero(dist >= 40)
    if len(end) == 0:
        return None
    e = end[0]
    seg = s[st:e + 1]
    top = seg.max()
    t_top = np.argmax(seg) / HZ
    t90 = np.flatnonzero(seg >= 0.9 * top)[0] / HZ
    return dict(top=top, t_top=t_top, t90=t90, fade=top - seg[-1])


def braking(s, x, y):
    """Hardest stop: peak deceleration, and the distance and time from 90% of entry speed to the slowest point."""
    s = smooth(s)
    pk = int(np.argmax(s[: max(len(s) * 2 // 3, 5)]))
    after = s[pk:]
    if len(after) < 6:
        return None
    k = pk + int(np.argmin(after[: 25]))
    v_in = s[pk]
    if v_in < 4.0 or s[k] > 0.6 * v_in:
        return None
    b0 = pk + np.flatnonzero(s[pk:k + 1] <= 0.9 * v_in)[0]
    d = np.hypot(np.diff(x[b0:k + 1]), np.diff(y[b0:k + 1])).sum()
    dec = -(np.gradient(s) * HZ)[pk:k + 1].min()
    return dict(entry=v_in, peak_decel=dec, stop_dist=d, stop_time=(k - b0) / HZ,
                stop_dist_norm=d / v_in)
