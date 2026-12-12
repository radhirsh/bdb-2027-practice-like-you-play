import pandas as pd
D='data/nfl-big-data-bowl-2027/'
pp=pd.read_csv(D+'player_play.csv',low_memory=False)
pl=pd.read_csv(D+'players.csv')
pp=pp.merge(pl[['nfl_id','nfl_position']],on='nfl_id')
print(pp.shape); print(pp.columns.tolist())
g=pp.groupby('nfl_position')
cols=['separation_at_pass_forward','target','route_ran','peak_pressure_probability_allowed','pressure_allowed','player_get_off','time_to_pressure','coverage_assignment','tackle','yards_after_catch','cushion']
print(g[cols].count().to_string())
print(pp.groupby('nfl_position').nfl_id.nunique().to_dict())
print(pp.groupby('nfl_position').size().to_dict())
gt=pd.read_csv(D+'game_tracking_2023.csv',nrows=300000)
print(gt.head(3).T); print(gt.event.value_counts().head(25).to_dict())
print('frames/play',gt.groupby(['game_id','play_id','nfl_id']).size().describe())
