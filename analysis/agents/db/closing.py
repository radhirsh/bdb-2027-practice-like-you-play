"""Closing on the catch point: for DB-plays where the targeted receiver is a cohort WR/TE (route_frames has his
tracking), the DB's closing speed toward the receiver's position at pass_arrived over 0.5/1.0 s after pass_forward."""
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.compute as pcm
D = 'data/nfl-big-data-bowl-2027/'
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'target'], low_memory=False)
g = pd.read_parquet('analysis/agents/db/game_db_plays.parquet', columns=['game_id', 'play_id', 'nfl_id'])
t = pp[pp.target == True][['game_id', 'play_id', 'nfl_id']].rename(columns={'nfl_id': 'rec'})
K = g.merge(t, on=['game_id', 'play_id'])
rf = pd.read_parquet('data/route_frames.parquet', columns=['game_id', 'play_id', 'nfl_id', 'x', 'y', 'event'])
rf = rf.merge(t.rename(columns={'rec': 'nfl_id'}), on=['game_id', 'play_id', 'nfl_id'])
cp = rf[rf.event.isin(['pass_arrived'])].groupby(['game_id', 'play_id']).first()[['x', 'y']].rename(columns={'x': 'cx', 'y': 'cy'})
K = K.merge(cp.reset_index(), on=['game_id', 'play_id'])
print('DB-plays with a catch point:', len(K))
ids = K.nfl_id.unique().tolist()
rows = []
for yr in (2023, 2024, 2025):
    tt = pc.read_csv(D + f'game_tracking_{yr}.csv', convert_options=pc.ConvertOptions(
        include_columns=['game_id', 'play_id', 'nfl_id', 'time', 'x', 'y', 'event'], column_types={'event': pa.string()}))
    tt = tt.filter(pcm.is_in(tt['nfl_id'], pa.array(ids, pa.int64()))).to_pandas()
    tt = tt.merge(K, on=['game_id', 'play_id', 'nfl_id']).sort_values(['game_id', 'play_id', 'nfl_id', 'time'])
    for (gg, p, pid), d in tt.groupby(['game_id', 'play_id', 'nfl_id'], sort=False):
        ev = d.event.to_numpy(); f = np.flatnonzero(ev == 'pass_forward')
        if len(f) == 0 or f[0] + 11 > len(d): continue
        f = f[0]
        dist = np.hypot(d.x.to_numpy() - d.cx.iloc[0], d.y.to_numpy() - d.cy.iloc[0])
        rows.append(dict(game_id=gg, play_id=p, nfl_id=pid, d0=dist[f], close05=(dist[f] - dist[f + 5]) / 0.5,
                         close10=(dist[f] - dist[f + 10]) / 1.0))
    del tt; print(yr, len(rows), flush=True)
pd.DataFrame(rows).to_parquet('analysis/agents/db/game_closing.parquet')
