"""Shared style + transition detection (copied from analysis/agents/db/combine_bp.py and game_db.py, returning frame indices)."""
import numpy as np, pandas as pd, matplotlib as mpl

HZ = 10
D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/final/visual/'
BLUE, VERM, GREY, LGREY, DGREY, ORANGE, SKY = '#0072B2', '#D55E00', '#8C8C8C', '#D9D9D9', '#404040', '#E69F00', '#56B4E9'
SOURCE = 'Data: NFL Big Data Bowl 2027'
DR = {'BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION': 'bp45', 'BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL': 'bp90'}


def style():
    mpl.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
        'legend.fontsize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': DGREY, 'axes.labelcolor': DGREY, 'xtick.color': DGREY, 'ytick.color': DGREY,
        'font.family': 'DejaVu Sans', 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})


def source(fig, extra=''):
    fig.text(0.99, 0.01, SOURCE + (('  |  ' + extra) if extra else ''), ha='right', va='bottom', fontsize=10, color=GREY)


def sm(v, w=3):
    return pd.Series(v).rolling(w, center=True, min_periods=1).mean().to_numpy()


def angdiff(a, b):
    return (a - b + 180) % 360 - 180


def circmean(h):
    return np.degrees(np.angle(np.mean(np.exp(1j * np.radians(h)))))


def combine_measure(d):
    """combine_bp.measure, also returning smoothed series and indices st (motion start), b (break onset), p (plant)."""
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
    return dict(x=x, y=y, s=s, acc=acc, st=st, b=b, p=p, h0=h0, v05=s[p + 5], v_bp=s[st:p + 1].max())


def game_transition(x, y, s, o, dr, ev):
    """game_db.play_feats backpedal part, returning indices i (bp start), j (bp end), p (plant)."""
    s = sm(s); acc = sm(np.gradient(s) * HZ); n = len(s)
    snap = np.flatnonzero(ev == 'ball_snap'); pf = np.flatnonzero(ev == 'pass_forward')
    if len(snap) == 0: return None
    sn = snap[0]
    end = min(pf[0] + 10 if len(pf) else sn + 50, n)
    bp = (np.abs(angdiff(o, dr)) > 135) & (s > 1.5)
    bp[:sn] = False; bp[end:] = False
    i = sn
    while i < end:
        if bp[i]:
            j = i
            while j < n and bp[j]: j += 1
            if j - i >= 5 and j + 11 <= n:
                lo, hi = max(j - 3, i), min(j + 6, n)
                p = lo + int(np.argmin(acc[lo:hi]))
                if p + 11 <= n:
                    return dict(x=np.asarray(x, float), y=np.asarray(y, float), s=s, acc=acc, i=i, j=j, p=p, sn=sn,
                                pf=pf[0] if len(pf) else None, v05=s[p + 5], v_bp=s[i:j].max())
                return None
            i = j
        else:
            i += 1
    return None


def canon(x, y, ref, h0_deg, side=None):
    """Translate so plant is at origin, rotate so the backpedal heading points down (-y), mirror so the break goes right."""
    X, Y = x - x[ref], y - y[ref]
    th = np.radians(h0_deg)               # heading measured from +y toward +x (np.arctan2(dx, dy))
    ux, uy = np.sin(th), np.cos(th)       # unit vector of backpedal motion
    # rotate so (ux, uy) -> (0, -1)
    ang = np.arctan2(-1, 0) - np.arctan2(uy, ux)
    c, s_ = np.cos(ang), np.sin(ang)
    Xr, Yr = c * X - s_ * Y, s_ * X + c * Y
    if side is None:
        side = np.sign(np.nanmean(Xr[ref:ref + 10])) or 1
    return Xr * side, Yr
