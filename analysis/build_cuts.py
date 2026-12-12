"""Measure the first cut of every Combine route drill and every game route; save both tables."""
import numpy as np
import pandas as pd
from cuts import measure_cut

D = 'data/nfl-big-data-bowl-2027/'

# Combine: receiver and tight-end route drills (straight-line and catch-adjustment drills excluded)
ROUTE_DRILLS = {
    'SLANT_ROUTE_LEFT': 'SLANT', 'SLOT_STRIKE_ROUTE_LEFT': 'SLANT',
    'CURL_ROUTE_RIGHT': 'HITCH', 'COMEBACK_ROUTE_RIGHT': 'HITCH',
    'SPEED_OUT_ROUTE_LEFT': 'OUT', 'SPEED_OUT_LEFT': 'OUT',
    'DAGGER_ROUTE_LEFT': 'IN', 'SLOT_SAIL_ROUTE_RIGHT': 'CORNER',
    'POST_CORNER_ROUTE_RIGHT': 'POST', 'POST_CORNER_ROUTE_LEFT': 'POST',
}
ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[(ct.entity_type == 'PLAYER')]
names = ct.drill_name.astype(str)
ct = ct[names.isin(ROUTE_DRILLS) | names.str.contains('ROUTE')]
rows = []
for (ev, pid, drill), d in ct.sort_values('time').groupby(['event_id', 'nfl_id', 'drill_name']):
    m = measure_cut(d.x.to_numpy(), d.y.to_numpy(), d.s.to_numpy())
    if m:
        rows.append(dict(event_id=ev, nfl_id=int(pid), drill_name=drill,
                         family=ROUTE_DRILLS.get(drill, 'OTHER'), **m))
cc = pd.DataFrame(rows)
cc.to_parquet('data/combine_cuts.parquet')
print('combine cuts', len(cc), 'players', cc.nfl_id.nunique())
print(cc.groupby('drill_name')[['turn', 'retention', 'decel', 'entry_speed']].median().round(2).to_string())

# Games: from the snap to the throw (or 4 s after the snap when no throw)
CUT_ROUTES = ['SLANT', 'HITCH', 'OUT', 'IN', 'CORNER', 'POST', 'CROSS']
pp = pd.read_csv(D + 'player_play.csv', low_memory=False,
                 usecols=['game_id', 'play_id', 'nfl_id', 'route_ran'])
pp = pp[pp.route_ran.isin(CUT_ROUTES)]
g = pd.read_parquet('data/route_frames.parquet').merge(pp, on=['game_id', 'play_id', 'nfl_id'])
g = g.sort_values(['game_id', 'play_id', 'nfl_id', 'time'])
rows = []
for (gid, play, pid), d in g.groupby(['game_id', 'play_id', 'nfl_id'], sort=False):
    ev = d.event.to_numpy()
    snap = np.flatnonzero(ev == 'ball_snap')
    if len(snap) == 0:
        continue
    st = snap[0]
    thr = np.flatnonzero(np.isin(ev, ['pass_forward', 'qb_sack', 'run', 'handoff', 'qb_spike']))
    thr = thr[thr > st]
    end = thr[0] if len(thr) else st + 40
    seg = d.iloc[st:end + 1]
    m = measure_cut(seg.x.to_numpy(), seg.y.to_numpy(), seg.s.to_numpy())
    if m:
        rows.append(dict(game_id=gid, play_id=play, nfl_id=int(pid),
                         route_ran=d.route_ran.iloc[0], **m))
gc = pd.DataFrame(rows)
gc.to_parquet('data/game_cuts.parquet')
print('game cuts', len(gc), 'players', gc.nfl_id.nunique())
print(gc.groupby('route_ran')[['turn', 'retention', 'decel', 'entry_speed']].median().round(2).to_string())
