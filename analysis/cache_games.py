# Cache game tracking frames for WR/TE route plays to parquet (data/ stays local and gitignored).
import pandas as pd, pyarrow.csv as pc, pyarrow.compute as pcm, pyarrow as pa, pyarrow.parquet as pq
D='data/nfl-big-data-bowl-2027/'
pp=pd.read_csv(D+'player_play.csv',low_memory=False)
pl=pd.read_csv(D+'players.csv')
pp=pp.merge(pl[['nfl_id','nfl_position']],on='nfl_id')
r=pp[pp.route_ran.notna()]
print(r.route_ran.value_counts().to_string())
print(r.nfl_position.value_counts().to_dict())
keys=r[['game_id','play_id','nfl_id']].drop_duplicates()
ids=set(keys.nfl_id)
parts=[]
for yr in (2023,2024,2025):
    t=pc.read_csv(D+f'game_tracking_{yr}.csv',convert_options=pc.ConvertOptions(column_types={'event':pa.string()}))
    t=t.filter(pcm.is_in(t['nfl_id'],pa.array(list(ids))))
    df=t.to_pandas().merge(keys,on=['game_id','play_id','nfl_id'])
    print(yr,len(df)); parts.append(df)
g=pd.concat(parts); g.to_parquet('data/route_frames.parquet'); print('saved',len(g))
