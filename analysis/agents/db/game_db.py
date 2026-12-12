"""Per-play DB movement in games: throw reaction (from pass_forward) and backpedal->drive transitions (o vs dir)."""
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.compute as pcm
HZ = 10
D = 'data/nfl-big-data-bowl-2027/'
pl = pd.read_csv(D + 'players.csv')
ids = pl[pl.nfl_position.isin(['CB', 'SS', 'FS', 'DB'])].nfl_id.tolist()

def sm(v, w=3):
    return pd.Series(v).rolling(w, center=True, min_periods=1).mean().to_numpy()

def angdiff(a, b):
    return (a - b + 180) % 360 - 180

def circmean(h):
    return np.degrees(np.angle(np.mean(np.exp(1j * np.radians(h)))))

def play_feats(x, y, s, o, dr, ev):
    out = {}
    s = sm(s); acc = sm(np.gradient(s) * HZ); n = len(s)
    snap = np.flatnonzero(ev == 'ball_snap'); pf = np.flatnonzero(ev == 'pass_forward')
    if len(snap) == 0: return None
    sn = snap[0]
    if len(pf) and pf[0] + 11 <= n:
        f = pf[0]
        a1 = acc[f:f + 11]
        out.update(r_s0=s[f], r_v05=s[f + 5], r_v10=s[f + 10], r_gain05=s[f + 5] - s[f], r_gain10=s[f + 10] - s[f],
                   r_accpk=a1.max(), r_t_accpk=np.argmax(a1) / HZ,
                   r_turn=abs(angdiff(circmean(dr[f + 8:f + 11]), circmean(dr[f - 2:f + 1]))) if f >= 2 else np.nan)
    # backpedal: moving opposite to facing (|o-dir| > 135) at > 1.5 yd/s, >= 0.5 s, after the snap, before pass + 1 s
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
                    pk = i + int(np.argmax(s[i:j]))
                    v_bp = s[pk]
                    up = np.flatnonzero(s[p:] >= v_bp + 0.5)
                    out.update(b_speed=v_bp, b_len=(j - i) / HZ, b_plant_acc=acc[p], b_dip=v_bp - s[p:p + 6].min(),
                               b_reacc=acc[p:p + 11].max(), b_v05=s[p + 5], b_v10=s[p + 10], b_gain10=s[p + 10] - s[p],
                               b_t_trans=(p + up[0] - pk) / HZ if len(up) and up[0] <= 30 else np.nan,
                               b_turn=abs(angdiff(circmean(dr[p + 8:p + 11]), circmean(dr[i:j]))),
                               b_before_pf=float(len(pf) > 0 and j <= pf[0]))
                break
            i = j
        else:
            i += 1
    return out or None

rows = []
for yr in (2023, 2024, 2025):
    t = pc.read_csv(D + f'game_tracking_{yr}.csv', convert_options=pc.ConvertOptions(
        include_columns=['game_id', 'play_id', 'nfl_id', 'time', 'x', 'y', 's', 'o', 'dir', 'event'],
        column_types={'event': pa.string()}))
    t = t.filter(pcm.is_in(t['nfl_id'], pa.array(ids, pa.int64()))).to_pandas()
    t = t.sort_values(['game_id', 'play_id', 'nfl_id', 'time'])
    print(yr, len(t), flush=True)
    for (g, p, pid), d in t.groupby(['game_id', 'play_id', 'nfl_id'], sort=False):
        f = play_feats(d.x.to_numpy(), d.y.to_numpy(), d.s.to_numpy(), d.o.to_numpy(), d.dir.to_numpy(), d.event.to_numpy())
        if f: rows.append(dict(game_id=g, play_id=p, nfl_id=pid, season=yr, **f))
    del t
    pd.DataFrame(rows).to_parquet('analysis/agents/db/game_db_plays.parquet')
    print(yr, 'done', len(rows), flush=True)
