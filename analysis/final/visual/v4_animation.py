"""Case-play animation: Darrell Luter (40: 4.46, Combine Drive z +1.8) vs Andru Phillips (40: 4.48, z -0.5).
Top row: their Combine 45-degree reps (same break side). Bottom row: a matched in-game backpedal->break each
(regular season, zone, same backpedal speed and length, expected v0.5 2.76 vs 2.82 yd/s). Synced on the plant (t = 0)."""
import sys; sys.path.insert(0, 'analysis/final/visual')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from vis_common import *

style()
F = pd.read_parquet(OUT + 'case_frames.parquet')
LB = pd.read_csv(OUT + 'drive_plus_leaderboard_cb.csv').set_index('nfl_id')
CAND = pd.read_csv(OUT + 'case_candidates.csv').set_index('nfl_id')
P = [dict(id=56020, name='Darrell Luter', col=BLUE, pick=155, forty=4.46, ev='64066606e3d8e72dcd850891-2023', g=(2024010710, 2842)),
     dict(id=57191, name='Andru Phillips', col=VERM, pick=70, forty=4.48, ev='20240301100300_1709327938563_000', g=(2025100504, 1283))]
T0, T1 = -1.5, 1.0
tgrid = np.round(np.arange(T0, T1 + 1e-9, 0.1), 1)

for q in P:
    d = F[(F.src == 'combine') & (F.event_id == q['ev'])].sort_values('time')
    m = combine_measure(d); p = m['p']
    X, Y = canon(m['x'], m['y'], p, m['h0'], side=None)
    q['c'] = dict(X=X, Y=Y, s=m['s'], t=(np.arange(len(X)) - p) / HZ, v05=m['s'][p + 5])
    g = F[(F.src == 'game') & (F.game_id == q['g'][0]) & (F.play_id == q['g'][1])]
    me = g[g.nfl_id == q['id']].sort_values('time')
    mm = game_transition(me.x.to_numpy(), me.y.to_numpy(), me.s.to_numpy(), me.o.to_numpy(), me.dir.to_numpy(), me.event.to_numpy())
    i, j, p = mm['i'], mm['j'], mm['p']
    h0 = np.degrees(np.arctan2(mm['x'][j - 1] - mm['x'][i], mm['y'][j - 1] - mm['y'][i]))
    Xg, Yg = canon(mm['x'], mm['y'], p, h0)
    side = np.sign(np.nanmean((Xg)[p:p + 10])) or 1
    # other players on the play, same transform (for context), frames aligned by time stamp
    times = me.time.to_numpy(); others = []
    for oid, od in g[(g.nfl_id != q['id'])].groupby(g.nfl_id.fillna(-1)):
        od = od.set_index('time').reindex(times)
        ox, oy = canon(np.r_[od.x.to_numpy(), mm['x'][p]], np.r_[od.y.to_numpy(), mm['y'][p]], len(od), h0, side=1)
        others.append((ox[:-1] * side, oy[:-1]))
    q['g_'] = dict(X=Xg, Y=Yg, s=mm['s'], t=(np.arange(len(Xg)) - p) / HZ, v05=mm['s'][p + 5], others=others,
                   bp=(np.arange(len(Xg)) >= i) & (np.arange(len(Xg)) < p))
    q['exp'] = CAND.expected_v05[q['id']]
    print(q['name'], 'combine v05', round(q['c']['v05'], 2), 'game v05', round(q['g_']['v05'], 2), 'expected', round(q['exp'], 2))

def at(series, tt):
    k = int(np.argmin(np.abs(series['t'] - tt))); return k

fig = plt.figure(figsize=(14, 8.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.55], left=0.05, right=0.985, top=0.80, bottom=0.11, wspace=0.28, hspace=0.38)
rows = [('c', 'Combine 45° drill'), ('g_', 'In-game backpedal → break')]
art = []
for r, (key, lab) in enumerate(rows):
    lim = dict(c=(-6, 8, -9, 12), g_=(-2.5, 4.5, -3.0, 5.0))[key]
    axs = []
    for cidx, q in enumerate(P):
        ax = fig.add_subplot(gs[r, cidx]); axs.append(ax)
        S = q[key]
        ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(LGREY)
        win = (S['t'] >= T0) & (S['t'] <= T1)
        ax.plot(S['X'][win], S['Y'][win], color=LGREY, lw=5, solid_capstyle='round', zorder=1)
        ax.plot([lim[0] + 0.4, lim[0] + 1.4], [lim[2] + 0.5] * 2, color=DGREY, lw=2); ax.text(lim[0] + 0.9, lim[2] + 0.75, '1 yd', ha='center', fontsize=10, color=DGREY)
        if r == 0:
            ax.set_title(f"{q['name']}\nCB · pick {q['pick']} · 40: {q['forty']:.2f}", color=q['col'], fontsize=15, loc='center')
        if cidx == 0:
            ax.text(-0.08, 0.5, lab, transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=14, fontweight='bold', color=DGREY)
        oth = []
        trail, = ax.plot([], [], '-', color=q['col'], lw=3, zorder=2)
        dot, = ax.plot([], [], 'o', color=q['col'], ms=14, mec='white', mew=1.5, zorder=4)
        star, = ax.plot([], [], '*', color='black', ms=20, zorder=5)
        ring, = ax.plot([], [], 'o', mfc='none', mec=q['col'], mew=3, ms=20, zorder=5)
        spd = ax.text(0.97, 0.95, '', transform=ax.transAxes, ha='right', va='top', fontsize=14, fontweight='bold', color=q['col'])
        art.append(dict(kind='path', S=S, q=q, trail=trail, dot=dot, star=star, ring=ring, spd=spd, oth=oth))
    ax = fig.add_subplot(gs[r, 2])
    ax.axvspan(0, 0.5, color=GREY, alpha=0.15, lw=0); ax.axvline(0, color='black', lw=1.3)
    ax.text(0.25, 0.03, '0.5 s\ndrive\nwindow', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=10.5, color=DGREY)
    ax.text(-0.03, 0.97, 'plant', transform=ax.get_xaxis_transform(), ha='right', va='top', fontsize=11)
    ax.set_xlim(T0, T1 + 0.62); ax.set_ylim(*dict(c=(3.5, 8.5), g_=(0.0, 6.0))[key])
    ax.set_ylabel('speed (yd/s)'); ax.set_xlabel('seconds from the plant' if r == 1 else '')
    ax.set_title('Combine speed trace' if r == 0 else 'Game speed trace', fontsize=14)
    cur = ax.axvline(T0, color=DGREY, lw=1, ls=':')
    lines = []
    for q in P:
        ln, = ax.plot([], [], color=q['col'], lw=3)
        pt, = ax.plot([], [], 'o', color=q['col'], ms=8)
        rg, = ax.plot([], [], 'o', mfc='white', mec=q['col'], mew=2.5, ms=12, zorder=5)
        vt = ax.text(0, 0, '', fontsize=12, fontweight='bold', color=q['col'], va='center')
        lines.append((q, ln, pt, vt, rg))
    if key == 'g_':
        ax.text(0.02, 0.80, f"expected v0.5\n{P[0]['exp']:.2f} vs {P[1]['exp']:.2f}", transform=ax.transAxes,
                ha='left', va='top', fontsize=10.5, color=DGREY)
    art.append(dict(kind='speed', key=key, cur=cur, lines=lines))

clock = fig.text(0.985, 0.835, '', ha='right', fontsize=13, color=DGREY, family='DejaVu Sans Mono')
fig.text(0.01, 0.965, 'Same forty, different drive: Luter accelerates out of the plant faster, at the Combine and in games',
         fontsize=17, fontweight='bold')
fig.text(0.01, 0.925, f"Speed 0.5 s after the plant (yd/s), Luter vs Phillips — Combine {P[0]['c']['v05']:.2f} vs {P[1]['c']['v05']:.2f} · "
         f"matched game break {P[0]['g_']['v05']:.2f} vs {P[1]['g_']['v05']:.2f} · season DRIVE+ "
         f"{LB.drive_plus[P[0]['id']]:+.2f} vs {LB.drive_plus[P[1]['id']]:+.2f}", fontsize=12.5, color=DGREY)
fig.text(0.01, 0.893, 'Paths rotated: backpedal runs down, break goes right; star = plant, ring = +0.5 s. Game plays: regular-season zone snaps matched on backpedal speed and length.', fontsize=10.5, color=GREY)
source(fig, f"{P[0]['name']}: Week 18 2023 · {P[1]['name']}: Week 5 2025")

def draw(tt):
    for a in art:
        if a['kind'] == 'path':
            S = a['S']; k = at(S, tt); k0 = at(S, T0); kp = at(S, 0)
            a['trail'].set_data(S['X'][k0:k + 1], S['Y'][k0:k + 1]); a['dot'].set_data([S['X'][k]], [S['Y'][k]])
            a['star'].set_data(([S['X'][kp]], [S['Y'][kp]]) if tt >= 0 else ([], []))
            a['ring'].set_data(([S['X'][kp + 5]], [S['Y'][kp + 5]]) if tt >= 0.5 else ([], []))
            a['spd'].set_text(f"{S['s'][k]:.1f} yd/s")
            for o, (ox, oy) in zip(a['oth'], S.get('others', [])):
                if k < len(ox) and np.isfinite(ox[k]): o.set_data([ox[k]], [oy[k]])
                else: o.set_data([], [])
        else:
            a['cur'].set_xdata([tt, tt])
            for q, ln, pt, vt, rg in a['lines']:
                S = q[a['key']]; w = (S['t'] >= T0 - 1e-9) & (S['t'] <= tt + 1e-9)
                ln.set_data(S['t'][w], S['s'][w]); k = at(S, tt); pt.set_data([S['t'][k]], [S['s'][k]])
                if tt >= 0.5:
                    kp = at(S, 0.5); vt.set_position((1.04, S['s'][kp] + (0.25 if q is P[0] else -0.25))); vt.set_text(f"v0.5 {S['s'][kp]:.2f}"); rg.set_data([0.5], [S['s'][kp]])
                else:
                    vt.set_text(''); rg.set_data([], [])
    clock.set_text(f't = {tt:+.1f} s')
    return []

seq = [T0] * 6 + list(tgrid) + [T1] * 22
anim = FuncAnimation(fig, lambda i: draw(seq[i]), frames=len(seq), blit=False)
anim.save(OUT + 'anim_plant_and_drive.gif', writer=PillowWriter(fps=10), dpi=100)
draw(T1); fig.savefig(OUT + 'anim_plant_and_drive_keyframe.png', dpi=150)
import os; print('gif MB', round(os.path.getsize(OUT + 'anim_plant_and_drive.gif') / 1e6, 2), 'frames', len(seq))
