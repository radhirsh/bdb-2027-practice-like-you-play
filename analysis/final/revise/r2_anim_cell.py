# ANIMATION: Combine go rep and a representative regular-season GO route, on a field, synced from the first step / snap
# Representative NFL rep (outcome-blind): among the player's regular-season GO routes that last >= 6 s after the snap and
# stay within 5 yd of their starting lane for the first 4 s (a clean vertical stem), the one whose top speed is closest
# to the median top speed of all his GO routes.
gseason = gm.set_index('game_id').season
GOR = {pid: RT[(RT.nfl_id == pid) & (RT.route_ran == 'GO')].dropna(subset=['top']) for pid in PAIR}
frames_ = []
for yr in sorted({int(gseason[g]) for v in GOR.values() for g in v.game_id}):
    gids_ = pa.array(sorted({int(g) for v in GOR.values() for g in v.game_id if int(gseason[g]) == yr}), pa.int64())
    rd = pacsv.open_csv(D + f'game_tracking_{yr}.csv', read_options=pacsv.ReadOptions(block_size=1 << 26),
                        convert_options=pacsv.ConvertOptions(include_columns=['game_id', 'play_id', 'nfl_id', 'time', 'x', 'y',
                                                                              's', 'event'],
                                                             column_types=GTYPES))
    for b in rd:
        b = b.filter(pacomp.and_(pacomp.is_in(b.column('game_id'), value_set=gids_),
                                 pacomp.is_in(b.column('nfl_id'), value_set=pa.array(list(PAIR), pa.int32()))))
        if b.num_rows: frames_.append(b.to_pandas())
GF = pd.concat(frames_).sort_values(['nfl_id', 'game_id', 'play_id', 'time'])
REP = {}
for pid in PAIR:
    g_ = GOR[pid].set_index(['game_id', 'play_id'])
    ok_ = []
    for (gid, plid), d in GF[GF.nfl_id == pid].groupby(['game_id', 'play_id']):
        if (gid, plid) not in g_.index: continue
        sn = np.flatnonzero(d.event.to_numpy() == 'ball_snap')
        if len(sn) == 0 or len(d) - sn[0] < 61: continue
        yy = d.y.to_numpy()[sn[0]:sn[0] + 41]
        if np.abs(yy - yy[0]).max() <= 5: ok_.append((gid, plid))
    c_ = g_.loc[ok_]
    k_ = (c_.top - g_.top.median()).abs().idxmin()
    REP[pid] = dict(game_id=int(k_[0]), play_id=int(k_[1]), top=float(c_.top[k_]), med=float(g_.top.median()),
                    n_go=len(g_), n_clean=len(c_))


def path_from(x, y, s, k0, n):
    """Path from frame k0 for n frames, translated to start at 0 and turned so the route runs toward +x."""
    x, y, s = sm3(x)[k0:k0 + n], sm3(y)[k0:k0 + n], sm3(s)[k0:k0 + n]
    sgn = np.sign(x[-1] - x[0]) or 1.0
    return sgn * (x - x[0]), sgn * (y - y[0]), s


def along(px, py, frac):
    """Position at a fraction of the cumulative path length reached at each frame (for the ghost)."""
    d = np.r_[0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
    tgt = d * frac
    return np.interp(tgt, d, px), np.interp(tgt, d, py)


T_A = 60                                    # 6.0 s at 10 Hz, from the first step (Combine) or the snap (NFL)
go_exp_mod = sm.OLS(S.go, sm.add_constant(S[BASE])).fit()
TR = []
for pid, col in zip(PAIR, (BLUE, ORANGE)):
    r_ = S.loc[pid]
    cd = ct[(ct.event_id == r_.go_event_id) & (ct.nfl_id == pid) & (ct.drill_name == 'GO_ROUTE_RIGHT')]
    s3c = sm3(cd.s.to_numpy(float)); a0 = int(np.flatnonzero(s3c > 0.5)[0])
    cx, cy, cs = path_from(cd.x.to_numpy(float), cd.y.to_numpy(float), cd.s.to_numpy(float), a0, T_A)
    gexp_go = float(go_exp_mod.predict(sm.add_constant(S.loc[[pid], BASE], has_constant='add')).iloc[0])
    gcx, gcy = along(cx, cy, gexp_go / r_.go)
    v = REP[pid]
    gf = GF[(GF.game_id == v['game_id']) & (GF.play_id == v['play_id']) & (GF.nfl_id == pid)]
    k0 = int(np.flatnonzero(gf.event.to_numpy() == 'ball_snap')[0])
    nx, ny, ns = path_from(gf.x.to_numpy(float), gf.y.to_numpy(float), gf.s.to_numpy(float), k0, T_A)
    gnx, gny = along(nx, ny, GEXP[pid] / r_.g_top)
    TR.append(dict(pid=pid, name=r_.display_name, col=col, forty=r_.forty, go=r_.go, g_top=r_.g_top, g_exp=GEXP[pid],
                   gexp_go=gexp_go, pick=r_.draft_overall_pick, cx=cx, cy=cy, cs=cs, gcx=gcx, gcy=gcy,
                   nx=nx, ny=ny, ns=ns, gnx=gnx, gny=gny, rep=v))
    print(f"{r_.display_name}: Combine rep {len(cx)} frames, peak {cs.max():.2f}; NFL GO rep {v['game_id']}/{v['play_id']} "
          f"(top {v['top']:.2f}; median of his {v['n_go']} GO routes {v['med']:.2f}; {v['n_clean']} clean 6-s stems), "
          f"{len(nx)} frames after the snap")

LANE = {0: 6.0, 1: -6.0}
fig = plt.figure(figsize=(11, 8.2))
axc = fig.add_axes([0.02, 0.49, 0.66, 0.33]); axn = fig.add_axes([0.02, 0.08, 0.66, 0.33])
XMAX = max(max(t['cx'].max(), t['nx'].max()) for t in TR) + 4
for ax_, ttl in ((axc, 'Combine go route (from the first step)'),
                 (axn, 'NFL regular season: a typical GO route (from the snap)')):
    ax_.set_xlim(-3, XMAX); ax_.set_ylim(-12.5, 12.5); ax_.set_aspect('equal'); ax_.axis('off')
    ax_.add_patch(plt.Rectangle((-3, -12.5), XMAX + 3, 25, color='#F1F7EE', zorder=0))
    for yl in range(0, int(XMAX) + 1, 5):
        ax_.plot([yl, yl], [-12.5, 12.5], color='white' if yl % 10 else '#C9D8C5', lw=2 if yl % 10 == 0 else 1.2, zorder=1)
        if yl % 10 == 0 and yl > 0:
            ax_.text(yl, 12.2, f'{yl} yd', ha='center', va='top', fontsize=9.5, color=DGREY, zorder=2)
    ax_.set_title(ttl, loc='left', fontsize=13, fontweight='bold', pad=4)
ART = []
for i, t in enumerate(TR):
    ln = LANE[i]
    o = {}
    for ax_, px, py, gx, gy, sp in ((axc, t['cx'], t['cy'], t['gcx'], t['gcy'], t['cs']),
                                    (axn, t['nx'], t['ny'], t['gnx'], t['gny'], t['ns'])):
        trail, = ax_.plot([], [], color=t['col'], lw=3, alpha=.55, zorder=3)
        ghost, = ax_.plot([], [], 'o', mfc='white', mec=t['col'], mew=2.2, ms=13, zorder=4)
        dot, = ax_.plot([], [], 'o', color=t['col'], mec='black', mew=0.8, ms=13, zorder=5)
        lab = ax_.text(0, 0, '', fontsize=10.5, color=t['col'], fontweight='bold', va='center', ha='center', zorder=6,
                       clip_on=True)
        ART.append((t, ln, px, py + ln, gx, gy + ln, sp, trail, ghost, dot, lab))
    pk = f"{t['pick']:.0f}" if pd.notna(t['pick']) else 'UDFA'
    axc.text(1.02, 0.80 - 0.42 * i, f"{t['name']} (pick {pk})\nforty {t['forty']:.2f}\ngo-route peak {t['go']:.1f}\n"
             f"(forty + weight: {t['gexp_go']:.1f})", transform=axc.transAxes, color=t['col'], fontsize=10.5, va='top',
             linespacing=1.25)
    axn.text(1.02, 0.80 - 0.42 * i, f"{t['name']}\nseason game speed {t['g_top']:.2f}\n(forty + weight: {t['g_exp']:.2f})\n"
             f"this rep: top {t['rep']['top']:.1f}", transform=axn.transAxes, color=t['col'], fontsize=10.5, va='top',
             linespacing=1.25)
fig.text(0.01, 0.865, 'Hollow ghost = the same path at the speed his forty and weight predict (Combine: go-route peak; '
         'NFL: season game speed). Labels: peak speed so far (yd/s).', fontsize=10.5, color=DGREY)
fig.text(0.01, 0.975, f"Same forty ({TR[0]['forty']:.2f} vs {TR[1]['forty']:.2f}): {TR[0]['go'] - TR[1]['go']:.1f} yd/s apart on "
         f"the Combine go route,\n{TR[0]['g_top'] - TR[1]['g_top']:.1f} yd/s apart in season game speed "
         f"(the model predicted {pred_gap:.1f})", fontsize=15, fontweight='bold', va='top')
fig.text(0.01, 0.01, SRC + ' | pair: outcome-blind rule (same forty, weight within 10 lb, same class); NFL rep: a clean '
         'GO route at his median GO-route top speed', fontsize=8.5, color=DGREY)


def draw(f):
    k = min(f, T_A - 1)
    for t, ln, px, py, gx, gy, sp, trail, ghost, dot, lab in ART:
        kk = min(k, len(px) - 1)
        trail.set_data(px[:kk + 1], py[:kk + 1]); dot.set_data([px[kk]], [py[kk]]); ghost.set_data([gx[kk]], [gy[kk]])
        lab.set_position((px[kk], py[kk] + (2.6 if ln > 0 else -2.6)))
        lab.set_text(f'peak {sp[:kk + 1].max():.1f}')
    return []


ani = animation.FuncAnimation(fig, draw, frames=T_A + 20, interval=100, blit=False)
ani.save(FIG + 'anim_goroute.gif', writer=animation.PillowWriter(fps=10), dpi=80)
draw(T_A + 19); fig.savefig(FIG + 'anim_goroute_keyframe.png', dpi=120)
plt.close(fig)
for t in TR:
    print(f"{t['name']}: forty {t['forty']:.2f}, Go-Route Speed {t['go']:.2f}; season game top speed {t['g_top']:.2f} "
          f"(forty + weight predict {t['g_exp']:.2f})")
display(Image(filename=FIG + 'anim_goroute.gif'))
