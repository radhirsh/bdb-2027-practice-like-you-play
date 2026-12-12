"""anim_goroute.gif (+ static keyframe anim_goroute_keyframe.png): Trey Palmer vs Adonai Mitchell (equal forty).
Top row: each WR's fastest Combine GO_ROUTE_RIGHT rep, synced on movement start (sensor clocks can start early).
Bottom row: each WR's representative regular-season GO route (the one closest to his median GO-route top speed),
synced on the snap, with a ghost on the same path running at his forty-expected pace.

Ghost: PSOE's forty + weight expectation (animation_cases.json: ghost_speed_forty_expected) is in season units
(mean per-game max route speed). It is rescaled to per-play units with the player's own ratio
  ghost_top = expected * (median GO-route top speed / season mean per-game max route speed),
and the ghost runs the player's path with every speed multiplied by k = ghost_top / this play's top speed.
Run from the project root after extract_anim_frames.py:
    .venv\\Scripts\\python.exe submission\\figures\\src\\make_animation.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from figstyle import *

style()
F = pd.read_parquet(FIN + 'figcache/anim_frames.parquet')
F['time'] = pd.to_datetime(F.time)
CASES = json.load(open(FIN + 'goroute/animation_cases.json'))['cases']
PS = pd.read_csv(FIN + 'goroute/psoe_leaderboard.csv').set_index('nfl_id')
COL = {CASES[0]['name']: BLUE, CASES[1]['name']: VERM}
LANE = {CASES[0]['name']: 2.4, CASES[1]['name']: -2.6}
GHOST_DY = -1.35
HZ = 10
T_END = 6.5
tgrid = np.round(np.arange(0, T_END + 1e-9, 0.1), 1)


def sm3(v):
    return pd.Series(v).rolling(3, center=True, min_periods=1).mean().to_numpy()


def prep(d, t0_idx):
    """Rotate so the run goes left -> right from the start point; return t, downfield, lateral, speed, arc length."""
    x, y, s = sm3(d.x.to_numpy(float)), sm3(d.y.to_numpy(float)), sm3(d.s.to_numpy(float))
    x, y, s = x[t0_idx:], y[t0_idx:], s[t0_idx:]
    j = int(np.argmax(np.hypot(x - x[0], y - y[0])))           # furthest point from the start
    u = np.array([x[j] - x[0], y[j] - y[0]]); u /= np.linalg.norm(u)
    dx, dy = x - x[0], y - y[0]
    down, lat = dx * u[0] + dy * u[1], -dx * u[1] + dy * u[0]
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    return dict(t=np.arange(len(x)) / HZ, down=down, lat=np.clip(0.3 * lat, -1.1, 1.1), s=s, arc=arc)


R = {}
for c in CASES:
    n = c['name']
    dc = F[(F.src == 'combine') & (F.name == n)].sort_values('time')
    st = int(np.flatnonzero(sm3(dc.s.to_numpy(float)) > 0.5)[0])
    C = prep(dc, st)
    dg = F[(F.src == 'game') & (F.name == n)].sort_values('time')
    snap = int(np.flatnonzero(dg.event.to_numpy() == 'ball_snap')[0])
    G = prep(dg, snap)
    route_top_mean = PS.loc[c['nfl_id'], 'game_route_top_mean']
    ghost_top = c['ghost_speed_forty_expected'] * c['game_go_play']['player_median_go_top'] / route_top_mean
    k = ghost_top / G['s'].max()
    G['k'] = k
    G['g_arc'] = k * G['arc']
    G['g_down'] = np.interp(G['g_arc'], G['arc'], G['down'])
    G['g_lat'] = np.interp(G['g_arc'], G['arc'], G['lat'])
    R[n] = dict(C=C, G=G, c=c)
    print(f"{n}: combine peak {C['s'].max():.2f} (json {c['go_route_speed']}), game top {G['s'].max():.2f}, "
          f"ghost top {ghost_top:.2f} (k {k:.3f}), lead at end {G['down'][-1] - G['g_down'][-1]:+.2f} yd")
    assert abs(C['s'].max() - c['go_route_speed']) < 0.02

fig = plt.figure(figsize=(13, 7.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], left=0.035, right=0.985, top=0.77, bottom=0.12,
                      wspace=0.14, hspace=0.42)
rows = [('C', 'Combine go route (fastest rep)', (-2, 62)), ('G', 'NFL regular season: a typical GO route', (-2, 40))]
art = []
for r, (key, lab, xl) in enumerate(rows):
    ax = fig.add_subplot(gs[r, 0])
    ax.set_xlim(*xl); ax.set_ylim(-5.2, 5.2); ax.set_yticks([])
    for sp in ('left', 'top', 'right'):
        ax.spines[sp].set_visible(False)
    for yd in range(0, xl[1] + 1, 10):
        ax.axvline(yd, color=XLGREY, lw=1.2, zorder=0)
    ax.set_xlabel('yards downfield from the start' if key == 'C' else 'yards downfield from the snap', fontsize=12)
    ax.set_title(lab, fontsize=14.5)
    pa = []
    for n, q in R.items():
        S, col, lane = q[key], COL[n], LANE[n]
        ax.text(xl[0] + 0.3, lane + 1.25, n, color=col, fontsize=12, fontweight='bold', va='bottom')
        trail, = ax.plot([], [], color=col, lw=3, alpha=0.6, solid_capstyle='round', zorder=2)
        ghost = None
        if key == 'G':
            ghost, = ax.plot([], [], 'o', ms=17, mfc='white', mec=col, mew=2.2, ls='none', alpha=0.9, zorder=3)
        dot, = ax.plot([], [], 'o', ms=15, color=col, mec='white', mew=1.5, zorder=4)
        spd = ax.text(0, 0, '', fontsize=12.5, fontweight='bold', color=col, va='center', ha='left', zorder=5)
        pa.append(dict(n=n, S=S, lane=lane, trail=trail, dot=dot, ghost=ghost, spd=spd, key=key))
    if key == 'G':
        ax.plot([], [], 'o', ms=12, mfc='white', mec=DGREY, mew=2, label='ghost: forty + weight expected pace')
        ax.legend(loc='upper right', frameon=False, fontsize=11.5)
    art.append(('path', pa))
    # speed trace
    ax = fig.add_subplot(gs[r, 1])
    ax.set_xlim(0, T_END); ax.set_ylim(0, 11.8)
    ax.set_ylabel('speed (yd/s)', fontsize=12); ax.set_xlabel('seconds' + (' from movement start' if key == 'C' else ' from the snap'), fontsize=12)
    ax.grid(color=XLGREY); ax.set_axisbelow(True)
    ax.set_title('Speed', fontsize=14.5)
    cur = ax.axvline(0, color=GREY, lw=1, ls=':')
    lines = []
    for n, q in R.items():
        S, col = q[key], COL[n]
        ln, = ax.plot([], [], color=col, lw=2.6)
        gl = ax.plot([], [], color=col, lw=1.6, ls='--', alpha=0.8)[0] if key == 'G' else None
        pk = ax.text(0, 0, '', fontsize=11.5, fontweight='bold', color=col, ha='center', va='bottom')
        lines.append(dict(S=S, ln=ln, gl=gl, pk=pk, key=key, n=n))
    art.append(('speed', cur, lines))

c0, c1 = CASES
header(fig, f'Same forty, different go route: {c0["name"]} vs {c1["name"]}',
       f'40-yard dash {c0["forty"]:.2f} vs {c1["forty"]:.2f} s. Combine go-route top speed {c0["go_route_speed"]:.2f} vs '
       f'{c1["go_route_speed"]:.2f} yd/s.\nBottom: one typical NFL GO route each; the hollow ghost runs his path at the '
       'pace his forty and weight predict.\nOn one play both stay level with their ghost: the go-route signal is a '
       'season average, not a single snap.', gap_in=0.42)
clock = fig.text(0.985, 0.785, '', ha='right', va='bottom', fontsize=13, color=DGREY, family='DejaVu Sans Mono')
footer(fig, 'Combine reps synced on movement start; game plays synced on the snap; regular season only')


def at(S, tt):
    return int(min(round(tt * HZ), len(S['t']) - 1))


def draw(tt):
    for a in art:
        if a[0] == 'path':
            for p in a[1]:
                S, k = p['S'], at(p['S'], tt)
                yy = p['lane'] + S['lat'][:k + 1]
                p['trail'].set_data(S['down'][:k + 1], yy)
                p['dot'].set_data([S['down'][k]], [yy[-1]])
                if p['ghost'] is not None:
                    p['ghost'].set_data([S['g_down'][k]], [p['lane'] + GHOST_DY + S['g_lat'][k]])
                p['spd'].set_position((S['down'][k] + 1.6, yy[-1]))
                p['spd'].set_text(f"{S['s'][k]:.1f}")
        else:
            _, cur, lines = a
            cur.set_xdata([tt, tt])
            for L in lines:
                S, k = L['S'], at(L['S'], tt)
                L['ln'].set_data(S['t'][:k + 1], S['s'][:k + 1])
                if L['gl'] is not None:
                    L['gl'].set_data(S['t'][:k + 1], S['k'] * S['s'][:k + 1])
                j = int(np.argmax(S['s']))
                if k >= j:
                    dx = -0.45 if L['n'] == CASES[0]['name'] else 0.45
                    L['pk'].set_position((min(S['t'][j] + dx, T_END - 0.4), S['s'][j] + 0.25)); L['pk'].set_text(f"{S['s'][j]:.2f}")
                else:
                    L['pk'].set_text('')
    clock.set_text(f't = {tt:3.1f} s')


seq = [0.0] * 5 + list(tgrid) + [T_END] * 25
anim = FuncAnimation(fig, lambda i: draw(seq[i]), frames=len(seq), blit=False)
anim.save(OUT + 'anim_goroute.gif', writer=PillowWriter(fps=10), dpi=80)
draw(T_END)
fig.savefig(OUT + 'anim_goroute_keyframe.png', dpi=DPI)
print('gif MB', round(os.path.getsize(OUT + 'anim_goroute.gif') / 1e6, 2), 'frames', len(seq))
