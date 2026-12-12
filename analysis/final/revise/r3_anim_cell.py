# ANIMATION: Combine go rep (top) and the regular-season play on which each player reached a season-typical per-game max
# (bottom), on a field, synced from the first step / the snap; right: every regular-season game's max speed.
# NFL rep rule (each player's own games only): among the plays that set his max speed for their game, keep GO routes
# with a clean vertical stem (within LAT_MAX yd of the starting lane from the snap to the peak frame), and take the one
# whose top speed is closest to his season game speed g_top (the mean of his per-game maxima).
gseason = gm.set_index('game_id').season
GMAX, CAND = {}, {}
for pid in PAIR:
    g_ = G[G.nfl_id == pid].dropna(subset=['top'])
    GMAX[pid] = g_.loc[g_.groupby('game_id').top.idxmax()]
    CAND[pid] = GMAX[pid][GMAX[pid].route_ran == 'GO']
    assert abs(GMAX[pid].top.mean() - S.g_top[pid]) < 1e-9           # g_top = mean of the per-game maxima
need_ = {(int(g), int(p)) for v in CAND.values() for g, p in zip(v.game_id, v.play_id)}
frames_ = []
for yr in sorted({int(gseason[g]) for g, _ in need_}):
    gids_ = pa.array(sorted({g for g, _ in need_ if int(gseason[g]) == yr}), pa.int64())
    rd = pacsv.open_csv(D + f'game_tracking_{yr}.csv', read_options=pacsv.ReadOptions(block_size=1 << 26),
                        convert_options=pacsv.ConvertOptions(include_columns=['game_id', 'play_id', 'nfl_id', 'time', 'x', 'y',
                                                                              's', 'event'],
                                                             column_types=GTYPES))
    for b in rd:
        b = b.filter(pacomp.and_(pacomp.is_in(b.column('game_id'), value_set=gids_),
                                 pacomp.is_in(b.column('nfl_id'), value_set=pa.array(list(PAIR), pa.int32()))))
        if b.num_rows: frames_.append(b.to_pandas())
GF = pd.concat(frames_).sort_values(['nfl_id', 'game_id', 'play_id', 'time'])
LAT_MAX = 4.0
REP = {}
for pid in PAIR:
    rows_ = []
    for _, r_ in CAND[pid].iterrows():
        d = GF[(GF.nfl_id == pid) & (GF.game_id == r_.game_id) & (GF.play_id == r_.play_id)]
        sn = np.flatnonzero(d.event.to_numpy() == 'ball_snap')
        if len(sn) == 0: continue
        x_, y_, s_ = (sm3(d[c].to_numpy(float))[sn[0]:sn[0] + 81] for c in ('x', 'y', 's'))
        k_ = int(np.argmax(np.where(s_ > 12.5, -1, s_)))
        rows_.append(dict(game_id=int(r_.game_id), play_id=int(r_.play_id), top=float(r_.top), t_peak=k_ / 10,
                          down_at_peak=abs(x_[k_] - x_[0]), lat=float(np.abs(y_[:k_ + 1] - y_[0]).max()), nfr=len(s_)))
    c_ = pd.DataFrame(rows_)
    ok_ = c_[c_.lat <= LAT_MAX]
    b_ = ok_.loc[(ok_.top - S.g_top[pid]).abs().idxmin()]
    REP[pid] = dict(b_.to_dict(), game_id=int(b_.game_id), play_id=int(b_.play_id), n_games=len(GMAX[pid]), n_go_max=len(CAND[pid]), n_clean=len(ok_))


def path_from(x, y, s, k0, n):
    """Path from frame k0 for n frames, translated to start at 0 and turned so the route runs toward +x.
    x is the long (downfield) axis in both Combine and game tracking; the direction of play is taken from the sign of
    the displacement at the end of the window (no play-direction column in the data)."""
    x, y, s = sm3(x)[k0:k0 + n], sm3(y)[k0:k0 + n], sm3(s)[k0:k0 + n]
    sgn = np.sign(x[-1] - x[0]) or 1.0
    return sgn * (x - x[0]), sgn * (y - y[0]), s


def along(px, py, frac):
    """Position at a fraction of the cumulative path length reached at each frame (for the ghost)."""
    d = np.r_[0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
    return np.interp(d * frac, d, px), np.interp(d * frac, d, py)


T_C = 70                                    # Combine: 7.0 s at 10 Hz from the first step (covers every peak)
T_N = int(min(min(REP[p]['nfr'] for p in PAIR), 60))   # NFL: same window for both reps, from the snap
T_A = max(T_C, T_N)
go_exp_mod = sm.OLS(S.go, sm.add_constant(S[BASE])).fit()
TR = []
for pid, col in zip(PAIR, (BLUE, ORANGE)):
    r_ = S.loc[pid]
    cd = ct[(ct.event_id == r_.go_event_id) & (ct.nfl_id == pid) & (ct.drill_name == 'GO_ROUTE_RIGHT')]
    s3c = sm3(cd.s.to_numpy(float)); a0 = int(np.flatnonzero(s3c > 0.5)[0])
    cx, cy, cs = path_from(cd.x.to_numpy(float), cd.y.to_numpy(float), cd.s.to_numpy(float), a0, T_C)
    assert abs(cs.max() - r_.go) < 1e-6, (cs.max(), r_.go)                 # the window holds his Go-Route Speed peak
    gexp_go = float(go_exp_mod.predict(sm.add_constant(S.loc[[pid], BASE], has_constant='add')).iloc[0])
    gcx, gcy = along(cx, cy, gexp_go / r_.go)
    v = REP[pid]
    gf = GF[(GF.game_id == v['game_id']) & (GF.play_id == v['play_id']) & (GF.nfl_id == pid)]
    k0 = int(np.flatnonzero(gf.event.to_numpy() == 'ball_snap')[0])
    nx, ny, ns = path_from(gf.x.to_numpy(float), gf.y.to_numpy(float), gf.s.to_numpy(float), k0, T_N)
    ny = np.zeros_like(nx)                                  # drawn straight downfield: yards gained toward the end zone
    assert abs(ns.max() - v['top']) < 1e-6 and nx[int(np.argmax(ns))] > 10         # peak inside the window, downfield
    gnx, gny = along(nx, ny, GEXP[pid] / v['top'])           # ghost peaks at his forty + weight expectation
    TR.append(dict(pid=pid, name=r_.display_name, col=col, forty=r_.forty, go=r_.go, g_top=r_.g_top, g_exp=GEXP[pid],
                   gexp_go=gexp_go, pick=r_.draft_overall_pick, cx=cx, cy=cy, cs=cs, gcx=gcx, gcy=gcy,
                   nx=nx, ny=ny, ns=ns, gnx=gnx, gny=gny, rep=v))
    print(f"{r_.display_name}: Combine peak {cs.max():.2f} at {np.argmax(cs) / 10:.1f} s; NFL rep {v['game_id']}/{v['play_id']} "
          f"(GO route; top {v['top']:.2f} at {v['t_peak']:.1f} s, {v['down_at_peak']:.1f} yd downfield, max lateral drift "
          f"{v['lat']:.1f} yd before the peak); it is the max-speed play of its game; {v['n_go_max']} of his {v['n_games']} "
          f"per-game maxima came on GO routes, {v['n_clean']} with a clean stem; season g_top {r_.g_top:.2f}")

LANE = {0: 6.0, 1: -6.0}
fig = plt.figure(figsize=(11, 8.2))
axc = fig.add_axes([0.02, 0.49, 0.66, 0.33]); axn = fig.add_axes([0.02, 0.08, 0.66, 0.33])
XMAX = max(max(t['cx'].max(), t['nx'].max()) for t in TR) + 4
for ax_, ttl in ((axc, 'Combine go route (from the first step)'),
                 (axn, 'NFL: the GO route on which he hit his typical game max (from the snap)')):
    ax_.set_xlim(-3, XMAX); ax_.set_ylim(-12.5, 12.5); ax_.set_aspect('equal'); ax_.axis('off')
    ax_.add_patch(plt.Rectangle((-3, -12.5), XMAX + 3, 25, color='#F1F7EE', zorder=0))
    for yl in range(0, int(XMAX) + 1, 5):
        ax_.plot([yl, yl], [-12.5, 12.5], color='white' if yl % 10 else '#C9D8C5', lw=2 if yl % 10 == 0 else 1.2, zorder=1)
        if yl % 10 == 0 and yl > 0:
            ax_.text(yl, 0, f'{yl} yd', ha='center', va='center', fontsize=9.5, color=DGREY, zorder=2)
    ax_.set_title(ttl, loc='left', fontsize=12.5, fontweight='bold', pad=4)
ART = []
for i, t in enumerate(TR):
    ln = LANE[i]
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

# right of the NFL field: every regular-season game's max speed (the season average is g_top)
axs = fig.add_axes([0.735, 0.125, 0.245, 0.25])
rng_j = np.random.default_rng(2027)
for i, t in enumerate(TR):
    gm_ = GMAX[t['pid']]
    yb = 1 - i
    axs.scatter(gm_.top, yb + rng_j.uniform(-0.17, 0.17, len(gm_)), s=16, color=t['col'], alpha=.45, lw=0, zorder=2)
    axs.plot([t['g_top']] * 2, [yb - 0.32, yb + 0.32], color=t['col'], lw=3.2, zorder=3)
    rp_ = gm_[(gm_.game_id == t['rep']['game_id'])].top.iloc[0]
    axs.plot(rp_, yb, 'o', ms=9, mfc='none', mec='black', mew=1.3, zorder=4)
    axs.text(t['g_top'] + 0.06, yb + 0.30, f"{t['g_top']:.2f} ({t['g_top'] - t['g_exp']:+.2f})", color=t['col'],
             fontsize=10.5, fontweight='bold', ha='left', va='bottom')
g_exp_ = np.mean([t['g_exp'] for t in TR])
assert abs(TR[0]['g_exp'] - TR[1]['g_exp']) < 0.02
axs.axvline(g_exp_, color=DGREY, lw=1.3, ls='--', zorder=1)
axs.text(g_exp_ - 0.05, -0.78, f'forty + weight\nexpect {g_exp_:.2f}', fontsize=9, color=DGREY, ha='right', va='bottom')
axs.set_ylim(-0.85, 1.75); axs.set_yticks([])
lo_ = min(GMAX[p].top.min() for p in PAIR); hi_ = max(GMAX[p].top.max() for p in PAIR)
axs.set_xlim(np.floor(lo_ * 2) / 2 - 0.1, np.ceil(hi_ * 2) / 2 + 0.1)
axs.spines['left'].set_visible(False); axs.tick_params(labelsize=9.5)
axs.set_xlabel('max speed per game (yd/s)', fontsize=9.5)
axs.set_title(f"Max speed per NFL game\n(bar = mean, {REP[PAIR[0]]['n_games']} / {REP[PAIR[1]]['n_games']} games;"
              "\nring = the play shown)", loc='left', fontsize=10.5,
              fontweight='bold', pad=4)

fig.text(0.01, 0.865, 'Hollow ghost = same path at the speed his forty + weight predict. Labels: peak speed so far (yd/s). '
         'NFL reps drawn as yards downfield.',
         fontsize=10.5, color=DGREY)
fig.text(0.01, 0.975, f"Same forty ({TR[0]['forty']:.2f} vs {TR[1]['forty']:.2f}): {TR[0]['go'] - TR[1]['go']:.1f} yd/s apart on "
         f"the Combine go route,\n{TR[0]['g_top'] - TR[1]['g_top']:.1f} yd/s apart in season game speed "
         f"(the model predicted {pred_gap:.1f})", fontsize=15, fontweight='bold', va='top')
fig.text(0.01, 0.01, SRC + ' | regular season | pair: outcome-blind rule (same forty, weight within 10 lb, same class)\n'
         f'NFL rep: of the plays that set his max speed in a game, the GO route (lane drift <= {LAT_MAX:.0f} yd before the peak) '
         'closest to his season mean', fontsize=8.5, color=DGREY)


def draw(f):
    for t, ln, px, py, gx, gy, sp, trail, ghost, dot, lab in ART:
        kk = min(f, len(px) - 1)
        trail.set_data(px[:kk + 1], py[:kk + 1]); dot.set_data([px[kk]], [py[kk]]); ghost.set_data([gx[kk]], [gy[kk]])
        off_ = 2.6 if ln > 0 else -2.6
        if abs(py[kk] + off_) > 11.3: off_ = -off_                    # keep the label inside the field
        lab.set_position((px[kk], py[kk] + off_))
        lab.set_text(f'peak {sp[:kk + 1].max():.1f}')
    return []


N_FR = T_A + 20
ani = animation.FuncAnimation(fig, draw, frames=N_FR, interval=100, blit=False)
ani.save(FIG + 'anim_goroute.gif', writer=animation.PillowWriter(fps=10), dpi=80)
draw(N_FR - 1); fig.savefig(FIG + 'anim_goroute_keyframe.png', dpi=120)
plt.close(fig)
print(f"GIF {os.path.getsize(FIG + 'anim_goroute.gif') / 1e6:.2f} MB, {N_FR} frames")
for t in TR:
    print(f"{t['name']}: forty {t['forty']:.2f}, Go-Route Speed {t['go']:.2f}; season game speed {t['g_top']:.2f} over "
          f"{REP[t['pid']]['n_games']} games (forty + weight predict {t['g_exp']:.2f}, difference {t['g_top'] - t['g_exp']:+.2f}); "
          f"NFL rep top {t['rep']['top']:.2f}")
display(Image(filename=FIG + 'anim_goroute.gif'))
