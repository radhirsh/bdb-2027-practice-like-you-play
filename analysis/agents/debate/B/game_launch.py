"""In-game rusher launch curves: speed 0..2.5 s after the snap on pass-rush reps (player_get_off not null).
Streams one season at a time with pyarrow, keeps only rusher nfl_ids. Output: game_launch_reps.parquet (per rep)
Run from project root: .venv\\Scripts\\python.exe analysis\\agents\\debate\\B\\game_launch.py
"""
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.compute as C
D = 'data/nfl-big-data-bowl-2027/'; OUT = 'analysis/agents/debate/B/'
ru = pd.read_parquet('data/rushers.parquet')
ids = pa.array(ru.index.astype('int64').tolist())
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'player_get_off'])
pp = pp[pp.player_get_off.notna() & pp.nfl_id.isin(ru.index)]
keys = set(zip(pp.game_id, pp.play_id, pp.nfl_id))
reps = []
for yr in [2023, 2024, 2025]:
    rd = pc.open_csv(D + f'game_tracking_{yr}.csv', read_options=pc.ReadOptions(block_size=1 << 26),
                     convert_options=pc.ConvertOptions(include_columns=['game_id', 'play_id', 'nfl_id', 'time', 's', 'x', 'y', 'event'],
                                                       column_types={'nfl_id': pa.float64(), 'event': pa.string()}))
    parts = []
    for b in rd:
        b = b.filter(C.is_in(b['nfl_id'], value_set=pa.array(ru.index.astype('float64').tolist())))
        if b.num_rows: parts.append(b.to_pandas())
    g = pd.concat(parts); del parts
    g['nfl_id'] = g.nfl_id.astype(int)
    g = g.sort_values(['game_id', 'play_id', 'nfl_id', 'time'])
    for (gid, pid, nid), d in g.groupby(['game_id', 'play_id', 'nfl_id'], sort=False):
        if (gid, pid, nid) not in keys: continue
        sn = np.flatnonzero(d.event.to_numpy() == 'ball_snap')
        if len(sn) == 0: continue
        s = d.s.to_numpy()[sn[0]:sn[0] + 26]
        if len(s) < 26: continue
        x = d.x.to_numpy()[sn[0]:]; y = d.y.to_numpy()[sn[0]:]
        ss = pd.Series(s).rolling(3, center=True, min_periods=1).mean().to_numpy()
        acc = np.gradient(ss) * 10
        disp10 = np.hypot(x[10] - x[0], y[10] - y[0]); disp15 = np.hypot(x[15] - x[0], y[15] - y[0])
        reps.append(dict(game_id=gid, play_id=pid, nfl_id=nid, season=yr, **{f's{k:02d}': s[k] for k in range(26)},
                         acc15=acc[:15].max(), disp10=disp10, disp15=disp15))
    print(yr, len(reps), flush=True); del g
R = pd.DataFrame(reps); R.to_parquet(OUT + 'game_launch_reps.parquet'); print(R.shape)
