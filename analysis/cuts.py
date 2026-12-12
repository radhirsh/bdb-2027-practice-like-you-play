"""Find the first cut of a route and measure it, identically for Combine drills and game routes.

Tracking is 10 Hz. Heading follows the NFL `dir` convention: degrees clockwise from +y.
"""
import numpy as np
import pandas as pd

HZ = 10
STEM_SPEED = 3.0   # yd/s: the route stem starts once the player reaches this speed
TURN_DEG = 25.0    # a heading change this large from the stem marks the cut


def heading(x, y):
    """Direction of motion from positions, NFL convention (0 = +y, clockwise)."""
    dx, dy = np.gradient(x), np.gradient(y)
    return np.degrees(np.arctan2(dx, dy)) % 360


def circ_mean(deg):
    r = np.radians(deg)
    return np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360


def ang_diff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def measure_cut(x, y, s):
    """Returns the first cut's measures, or None when the route has no clear cut.

    entry_speed: fastest speed in the second before the cut (yd/s)
    min_speed: slowest speed from 0.3 s before to 0.8 s after the cut (yd/s)
    retention: min_speed / entry_speed
    decel: peak braking (yd/s^2) from 1 s before to 0.5 s after the cut
    exit_gain: speed regained in the 0.8 s after the slowest frame (yd/s)
    turn: angle between the stem and the 0.3-0.8 s after the cut (deg)
    """
    n = len(s)
    if n < 15:
        return None
    xs = pd.Series(x).rolling(3, center=True, min_periods=1).mean().to_numpy()
    ys = pd.Series(y).rolling(3, center=True, min_periods=1).mean().to_numpy()
    ss = pd.Series(s).rolling(3, center=True, min_periods=1).mean().to_numpy()
    h = heading(xs, ys)
    fast = np.flatnonzero(ss >= STEM_SPEED)
    if len(fast) == 0:
        return None
    i0 = fast[0]
    if i0 + 4 >= n:
        return None
    stem = circ_mean(h[i0:i0 + 4])
    off = ang_diff(h, stem)
    cand = np.flatnonzero((np.arange(n) >= i0 + 4) & (off > TURN_DEG) & (ss > 1.0))
    if len(cand) == 0:
        return None
    b = cand[0]
    if b + 8 >= n:
        return None
    pre = slice(max(i0, b - HZ), b + 1)
    entry = ss[pre].max()
    win = slice(max(0, b - 3), b + 9)
    k = win.start + int(np.argmin(ss[win]))
    vmin = ss[k]
    dsdt = np.gradient(ss) * HZ
    decel = -dsdt[max(0, b - HZ):b + 6].min()
    after = ss[k:k + 9]
    exit_gain = after.max() - vmin
    turn = ang_diff(circ_mean(h[b + 3:b + 9]), stem)
    if entry < STEM_SPEED:
        return None
    return dict(cut_frame=int(b), entry_speed=entry, min_speed=vmin,
                retention=vmin / entry, decel=max(decel, 0.0),
                exit_gain=exit_gain, turn=turn, stem_frames=int(b - i0))
