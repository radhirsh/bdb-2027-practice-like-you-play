"""Revision 2, fix 8: pull the x/y frames of the representative regular-season GO route of each case-pair WR
(play chosen in r2_revise.py: the GO route whose top speed is closest to his median GO-route top speed).
Writes analysis/final/revise/r2_cache/anim_game_frames.parquet (local cache only; never shared).
Usage (project root): .venv/Scripts/python.exe analysis/final/revise/r2_extract_anim.py
"""
import json
import pandas as pd
import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc

OUT = 'analysis/final/revise/'
AN = json.load(open(OUT + 'r2_anim_plays.json'))
gm = pd.read_csv('data/nfl-big-data-bowl-2027/games.csv').set_index('game_id')
parts = []
for season in sorted({int(gm.season[v['game_id']]) for v in AN.values()}):
    want = [v for v in AN.values() if int(gm.season[v['game_id']]) == season]
    gids = pa.array([v['game_id'] for v in want], pa.int64())
    rd = pacsv.open_csv(f'data/nfl-big-data-bowl-2027/game_tracking_{season}.csv',
                        read_options=pacsv.ReadOptions(block_size=1 << 26),
                        convert_options=pacsv.ConvertOptions(
                            include_columns=['game_id', 'play_id', 'nfl_id', 'time', 'x', 'y', 's', 'event'],
                            column_types={'game_id': pa.int64(), 'play_id': pa.int32(), 'nfl_id': pa.int32(),
                                          'time': pa.string(), 'event': pa.string()}))
    for b in rd:
        b = b.filter(pc.is_in(b.column('game_id'), value_set=gids))
        if b.num_rows:
            parts.append(b.to_pandas())
    print(season, 'done', flush=True)
F = pd.concat(parts)
keep = []
for pid, v in AN.items():
    k = F[(F.game_id == v['game_id']) & (F.play_id == v['play_id'])]
    keep.append(k[(k.nfl_id == int(pid)) | k.nfl_id.isna()].assign(case_id=int(pid)))
F = pd.concat(keep).sort_values(['case_id', 'nfl_id', 'time'])
F.to_parquet(OUT + 'r2_cache/anim_game_frames.parquet')
print(F.groupby(['case_id', F.nfl_id.isna()]).size(), F.event.dropna().unique())
