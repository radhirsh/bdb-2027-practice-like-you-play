"""Step 1 (blind to game data): per-drill game-likeness from Combine tracking only. See preregistration.md."""
import numpy as np
import pandas as pd

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/final/specificity/'
drills = pd.read_csv('analysis/agents/audit/signal_map_full.csv', usecols=['drill']).drill.unique()
ct = pd.read_csv(D + 'combine_tracking.csv', usecols=['event_id', 'nfl_id', 'entity_type', 'time', 'drill_type',
                                                     'drill_name', 'x', 'y', 's'])
ct = ct[ct.entity_type == 'PLAYER'].sort_values(['event_id', 'time'])
ct['drill'] = ct.drill_type.str.replace('SKILL_DRILLS_', '') + ':' + ct.drill_name
ct = ct[ct.drill.isin(drills)]

rows = []
for (ev, pid, dr), d in ct.groupby(['event_id', 'nfl_id', 'drill'], sort=False):
    s = d.s.to_numpy(float)
    s3 = pd.Series(s).rolling(3, center=True, min_periods=1).mean().to_numpy()
    mv = np.flatnonzero(s3 > 0.5)
    if len(mv) < 11:
        continue
    a, b = mv[0], mv[-1]
    w = s3[a:b + 1]
    if w.max() > 12.5:
        continue
    xs = pd.Series(d.x.to_numpy(float)).rolling(3, center=True, min_periods=1).mean().to_numpy()[a:b + 1]
    ys = pd.Series(d.y.to_numpy(float)).rolling(3, center=True, min_periods=1).mean().to_numpy()[a:b + 1]
    k = int(np.argmax(w))
    rows.append(dict(event_id=ev, nfl_id=int(pid), drill=dr, peak=w.max(),
                     runup=np.hypot(xs[k] - xs[0], ys[k] - ys[0]), w=w))
A = pd.DataFrame(rows)
p40 = A[A.drill == 'FORTY_YARD_DASH:FORTY_YARD_DASH'].groupby('nfl_id').peak.max()
A['p40'] = A.nfl_id.map(p40)
A['share'] = A.peak / A.p40
A['above60'] = [np.mean(w > 0.6 * p) if p == p else np.nan for w, p in zip(A.w, A.p40)]
G = A.groupby('drill').agg(n_att=('peak', 'size'), n_att_p40=('p40', 'count'), a_share=('share', 'median'),
                           b_runup=('runup', 'median'), c_above60=('above60', 'median'))
G.loc[G.n_att_p40 < 15, 'a_share'] = np.nan
z = lambda v: (v - v.mean()) / v.std()
G['GL'] = pd.concat([z(G.a_share), z(G.b_runup)], axis=1).mean(1)
G['GL3'] = pd.concat([z(G.a_share), z(G.b_runup), z(G.c_above60)], axis=1).mean(1)
G.to_csv(OUT + 'game_likeness.csv')
print(G.sort_values('GL').round(3).to_string())
