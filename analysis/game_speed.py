"""Per player-game top speed from all game tracking (every rookie-cohort player, every snap)."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pc

D = 'data/nfl-big-data-bowl-2027/'
parts = []
for yr in (2023, 2024, 2025):
    t = pc.read_csv(D + f'game_tracking_{yr}.csv',
                    convert_options=pc.ConvertOptions(include_columns=['game_id', 'play_id', 'nfl_id', 's'],
                                                      column_types={'s': pa.float32()})).to_pandas()
    t = t.sort_values(['game_id', 'play_id', 'nfl_id'], kind='stable')
    # 0.3 s rolling mean removes single-frame spikes; > 12.5 yd/s (25.6 mph) is treated as a tracking error
    t['s3'] = t.groupby(['game_id', 'play_id', 'nfl_id'], sort=False).s.transform(
        lambda v: v.rolling(3, center=True, min_periods=3).mean())
    t = t[t.s3 < 12.5]
    play = t.groupby(['game_id', 'play_id', 'nfl_id']).s3.max().rename('play_top').reset_index()
    pg = play.groupby(['game_id', 'nfl_id']).play_top.agg(
        game_top='max', p90=lambda v: np.percentile(v, 90), plays='size').reset_index()
    pg['season'] = yr
    print(yr, len(t), 'frames', len(pg), 'player-games')
    parts.append(pg)
pd.concat(parts).to_parquet('data/game_speed.parquet')
