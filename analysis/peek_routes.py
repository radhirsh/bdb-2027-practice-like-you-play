import pandas as pd, numpy as np
D='data/nfl-big-data-bowl-2027/'
ct=pd.read_csv(D+'combine_tracking.csv')
ct=ct[(ct.entity_type=='PLAYER')&(ct.drill_type=='SKILL_DRILLS_WR')]
print(ct.drill_name.value_counts().to_string())
for name in ['SLANT_ROUTE_LEFT','CURL_ROUTE_RIGHT','SPEED_OUT_ROUTE_LEFT','COMEBACK_ROUTE_RIGHT']:
    e=ct[ct.drill_name==name].event_id.iloc[0]
    d=ct[ct.event_id==e].sort_values('time')
    hx=np.degrees(np.arctan2(np.diff(d.y.values),np.diff(d.x.values)))
    print('##',name,len(d))
    print(pd.DataFrame({'s':d.s.round(2).values,'a':d.a.round(2).values,'dir':d.dir.round(0).values,'x':d.x.round(1).values,'y':d.y.round(1).values}).iloc[::3].T.to_string(header=False))
# dir vs computed heading check
d=ct[ct.event_id==ct.event_id.iloc[0]].sort_values('time')
dx,dy=np.diff(d.x.values),np.diff(d.y.values)
for conv,h in [('atan2(dx,dy)',np.degrees(np.arctan2(dx,dy))%360),('atan2(dy,dx)',np.degrees(np.arctan2(dy,dx))%360)]:
    m=d.s.values[1:]>2
    diff=((h[m]-d.dir.values[1:][m]+180)%360-180)
    print(conv,'median abs diff',np.median(np.abs(diff)).round(1))
