import pandas as pd
D='data/nfl-big-data-bowl-2027/'
pl=pd.read_csv(D+'players.csv'); cr=pd.read_csv(D+'combine_results.csv'); cs=pd.read_csv(D+'player_career_successes.csv')
ct=pd.read_csv(D+'combine_tracking.csv')
print(pl.shape, cr.shape, cs.shape, ct.shape)
print(pl.nfl_position.value_counts().to_dict())
print(ct.entity_type.value_counts().to_dict())
ev=ct.groupby('event_id').agg(nfl_id=('nfl_id','first'),drill_type=('drill_type','first'),drill_name=('drill_name','first'),n=('x','size'))
print(ev.drill_type.value_counts().to_dict())
print(ev.groupby('drill_type').nfl_id.nunique().to_dict())
print(ev.drill_name.value_counts().head(45).to_string())
print(ev.n.describe())
print(ct.head(3).T)
