import pandas as pd
D='data/nfl-big-data-bowl-2027/'
ct=pd.read_csv(D+'combine_tracking.csv',usecols=['event_id','nfl_id','entity_type','drill_type','drill_name'])
for t in ['SKILL_DRILLS_OL','SKILL_DRILLS_DB']:
    e=ct[(ct.drill_type==t)&(ct.entity_type=='PLAYER')].groupby('drill_name').agg(att=('event_id','nunique'),players=('nfl_id','nunique'))
    print(t); print(e.sort_values('att',ascending=False).to_string())
