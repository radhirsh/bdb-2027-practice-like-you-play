"""Game analogues for every position, one pass per season, starting at ball_snap.

Per player-play (frames k = 0 at the snap):
  top   : max smoothed speed after the snap
  v05/v10 : smoothed speed 0.5 s / 1.0 s after the snap
  acc   : peak smoothed-speed derivative in the first 2.0 s after the snap
  dec   : peak deceleration (-d speed/dt) in the first 8.0 s after the snap
Speed is a centred 3-frame mean; frames with smoothed speed > 12.5 yd/s are tracking errors (NaN);
derivatives with |a| > 15 yd/s^2 are treated as spikes (NaN).
Output: analysis/agents/audit/game_player_play.parquet
"""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/agents/audit/'
parts = []
for yr in (2023, 2024, 2025):
    t = pc.read_csv(D + f'game_tracking_{yr}.csv', convert_options=pc.ConvertOptions(
        include_columns=['game_id', 'play_id', 'nfl_id', 's', 'event'],
        column_types={'s': pa.float32(), 'game_id': pa.int64(), 'play_id': pa.int32(), 'nfl_id': pa.int32()}))
    gid = t['game_id'].to_numpy(); pid = t['play_id'].to_numpy(); nid = t['nfl_id'].to_numpy()
    s = t['s'].to_numpy(zero_copy_only=False).astype(np.float64)
    snap = pc_eq = (t['event'].to_numpy(zero_copy_only=False) == 'ball_snap')
    del t
    n = len(s)
    new = np.ones(n, bool)
    new[1:] = (gid[1:] != gid[:-1]) | (pid[1:] != pid[:-1]) | (nid[1:] != nid[:-1])
    grp = np.cumsum(new) - 1
    start = np.flatnonzero(new)
    idx = np.arange(n) - start[grp]
    same_prev = np.zeros(n, bool); same_prev[1:] = ~new[1:]
    same_next = np.zeros(n, bool); same_next[:-1] = ~new[1:]
    sp = np.r_[np.nan, s[:-1]]; sn = np.r_[s[1:], np.nan]
    s3 = np.where(same_prev & same_next, (sp + s + sn) / 3, np.nan)
    s3[s3 > 12.5] = np.nan
    s3p = np.r_[np.nan, s3[:-1]]; s3n = np.r_[s3[1:], np.nan]
    acc = np.where(same_prev & same_next, (s3n - s3p) / 2 * 10, np.nan)
    acc[np.abs(acc) > 15] = np.nan
    # snap frame per group (first ball_snap tag)
    ng = grp[-1] + 1
    snap_idx = np.full(ng, -1)
    si = np.flatnonzero(snap)
    first = pd.Series(idx[si]).groupby(grp[si]).min()
    snap_idx[first.index.to_numpy()] = first.to_numpy()
    k = idx - snap_idx[grp]
    ok = (snap_idx[grp] >= 0) & (k >= 0) & (k <= 80)
    df = pd.DataFrame({'g': grp[ok], 'k': k[ok], 's3': s3[ok], 'acc': acc[ok]})
    play = pd.DataFrame({'game_id': gid[start], 'play_id': pid[start], 'nfl_id': nid[start]})
    del gid, pid, nid, s, s3, acc
    agg = df.groupby('g').agg(top=('s3', 'max'), nfr=('k', 'size'))
    agg['v05'] = df[df.k == 5].set_index('g').s3
    agg['v10'] = df[df.k == 10].set_index('g').s3
    agg['acc'] = df[df.k <= 20].groupby('g').acc.max()
    agg['dec'] = -df.groupby('g').acc.min()
    agg = play.iloc[agg.index].reset_index(drop=True).join(agg.reset_index(drop=True))
    agg = agg[agg.nfr >= 15]
    agg['season'] = yr
    print(yr, n, 'frames', len(agg), 'player-plays with a snap', flush=True)
    parts.append(agg)
    del df
pd.concat(parts).to_parquet(OUT + 'game_player_play.parquet')
