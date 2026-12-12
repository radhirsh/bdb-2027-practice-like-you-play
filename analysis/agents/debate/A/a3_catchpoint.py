"""A3: catch-point outcomes. For DB-plays where the targeted receiver is a cohort WR/TE (tracking available), get the DB's
distance to the receiver at pass_forward and pass_arrived. 'Primary defender' = DB closest (among cohort DBs) and <= 4 yd
at arrival. Outcomes: arrival separation, completion, EPA, yards after catch."""
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.compute as pcm
D = 'data/nfl-big-data-bowl-2027/'
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'target', 'pass_result', 'expected_points_added',
                 'yards_after_catch', 'rec_yards', 'pass_length', 'yards_gained'], low_memory=False)
g = pd.read_parquet('analysis/agents/db/game_db_plays.parquet', columns=['game_id', 'play_id', 'nfl_id'])
t = pp[pp.target == True].rename(columns={'nfl_id': 'rec'}).drop(columns='target')
K = g.merge(t, on=['game_id', 'play_id'])
rf = pd.read_parquet('data/route_frames.parquet', columns=['game_id', 'play_id', 'nfl_id', 'x', 'y', 'event'])
rf = rf.merge(t[['game_id', 'play_id', 'rec']].rename(columns={'rec': 'nfl_id'}), on=['game_id', 'play_id', 'nfl_id'])
ra = rf[rf.event == 'pass_arrived'].groupby(['game_id', 'play_id']).first()[['x', 'y']].rename(columns={'x': 'rax', 'y': 'ray'})
rp = rf[rf.event == 'pass_forward'].groupby(['game_id', 'play_id']).first()[['x', 'y']].rename(columns={'x': 'rfx', 'y': 'rfy'})
K = K.merge(ra.join(rp, how='inner').reset_index(), on=['game_id', 'play_id'])
print('DB-plays with receiver tracked at forward+arrival:', len(K), flush=True)
rows = []
for yr in (2023, 2024, 2025):
    tt = pc.read_csv(D + f'game_tracking_{yr}.csv', convert_options=pc.ConvertOptions(
        include_columns=['game_id', 'play_id', 'nfl_id', 'x', 'y', 'event'], column_types={'event': pa.string()}))
    tt = tt.filter(pcm.is_in(tt['nfl_id'], pa.array(K.nfl_id.unique().tolist(), pa.int64())))
    tt = tt.filter(pcm.is_in(tt['event'], pa.array(['pass_forward', 'pass_arrived']))).to_pandas()
    tt = tt.groupby(['game_id', 'play_id', 'nfl_id', 'event'])[['x', 'y']].first().unstack('event')
    tt.columns = [f'{a}_{b}' for a, b in tt.columns]; rows.append(tt.reset_index()); print(yr, len(tt), flush=True)
T = pd.concat(rows)
K = K.merge(T, on=['game_id', 'play_id', 'nfl_id'])
K['sep_fwd'] = np.hypot(K.x_pass_forward - K.rfx, K.y_pass_forward - K.rfy)
K['sep_arr'] = np.hypot(K.x_pass_arrived - K.rax, K.y_pass_arrived - K.ray)
K['closest'] = K.groupby(['game_id', 'play_id']).sep_arr.rank(method='first') == 1
K.to_parquet('analysis/agents/debate/A/a3_catchpoint.parquet')
print(K[['sep_fwd', 'sep_arr']].describe().round(2)); print('primary (closest & <=4yd):', (K.closest & (K.sep_arr <= 4)).sum())
