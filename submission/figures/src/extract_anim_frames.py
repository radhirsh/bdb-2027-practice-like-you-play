"""Extract the raw tracking frames for the go-route animation pair (analysis/final/goroute/animation_cases.json).
Writes a local cache (NOT part of the submission; the competition data stay on this machine):
    analysis/final/figcache/anim_frames.parquet
Run from the project root:  .venv\\Scripts\\python.exe submission\\figures\\src\\extract_anim_frames.py
"""
import json
import os

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pcomp
import pyarrow.csv as pc

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/final/figcache/'
os.makedirs(OUT, exist_ok=True)
cases = json.load(open('analysis/final/goroute/animation_cases.json'))['cases']
gm = pd.read_csv(D + 'games.csv').set_index('game_id')
parts = []

ct = pd.read_csv(D + 'combine_tracking.csv', usecols=['event_id', 'nfl_id', 'entity_type', 'time', 'drill_name', 'x', 'y', 's'])
for c in cases:
    d = ct[(ct.event_id == c['combine_go_event_id']) & (ct.nfl_id == c['nfl_id']) & (ct.entity_type == 'PLAYER')]
    parts.append(d.assign(src='combine', name=c['name'], event=None)[['src', 'name', 'nfl_id', 'time', 'x', 'y', 's', 'event']])
del ct

for c in cases:
    gid, pid = c['game_go_play']['game_id'], c['game_go_play']['play_id']
    assert gm.loc[gid, 'season_type'] == 'REG'
    season = int(gm.loc[gid, 'season'])
    rd = pc.open_csv(D + f'game_tracking_{season}.csv', read_options=pc.ReadOptions(block_size=1 << 26),
                     convert_options=pc.ConvertOptions(
                         include_columns=['game_id', 'play_id', 'nfl_id', 'time', 'x', 'y', 's', 'event'],
                         column_types={'game_id': pa.int64(), 'play_id': pa.int32(), 'nfl_id': pa.float64(),
                                       'time': pa.string(), 'event': pa.string()}))
    keep = []
    for b in rd:
        m = pcomp.and_(pcomp.equal(b.column('game_id'), gid), pcomp.equal(b.column('play_id'), pid))
        f = b.filter(m)
        if f.num_rows:
            keep.append(f)
    g = pa.Table.from_batches(keep).to_pandas()
    g = g[g.nfl_id == c['nfl_id']]
    print(c['name'], season, gid, pid, len(g), 'frames')
    parts.append(g.assign(src='game', name=c['name'])[['src', 'name', 'nfl_id', 'time', 'x', 'y', 's', 'event']])

pd.concat(parts, ignore_index=True).to_parquet(OUT + 'anim_frames.parquet')
print('wrote', OUT + 'anim_frames.parquet')
