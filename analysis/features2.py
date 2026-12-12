"""Pre-specified Combine tracking features (launch, top speed, braking) and game counterparts.

Combine: 40-yard dash launch/top-speed profile; braking in the stop routes (curl, comeback, hook, slot strike).
Games:   launch after the snap, and braking into hitches, for every WR/TE route.
"""
import numpy as np
import pandas as pd

from movelib import launch, forty_profile, braking

D = 'data/nfl-big-data-bowl-2027/'


ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[ct.entity_type == 'PLAYER'].sort_values('time')
rows = []
for (ev, pid, drill), d in ct[ct.drill_type == 'FORTY_YARD_DASH'].groupby(['event_id', 'nfl_id', 'drill_name']):
    x, s = d.x.to_numpy(), d.s.to_numpy()
    a, b = launch(s), forty_profile(x, s)
    if a and b:
        rows.append(dict(nfl_id=int(pid), event_id=ev, **a, **b))
f40 = pd.DataFrame(rows)
STOPS = ['CURL_ROUTE_RIGHT', 'COMEBACK_ROUTE_RIGHT', 'HOOK_ROUTE_RIGHT', 'SLOT_STRIKE_ROUTE_LEFT']
rows = []
for (ev, pid, drill), d in ct[ct.drill_name.isin(STOPS)].groupby(['event_id', 'nfl_id', 'drill_name']):
    r = braking(d.s.to_numpy(), d.x.to_numpy(), d.y.to_numpy())
    if r:
        rows.append(dict(nfl_id=int(pid), event_id=ev, drill_name=drill, **r))
stp = pd.DataFrame(rows)
for c in ['peak_decel', 'stop_dist', 'stop_time', 'stop_dist_norm']:
    stp[c + '_z'] = stp.groupby('drill_name')[c].transform(lambda v: (v - v.mean()) / v.std())
f40.to_parquet('data/combine_forty.parquet')
stp.to_parquet('data/combine_stops.parquet')
print('forty attempts', len(f40), 'players', f40.nfl_id.nunique())
print('stop-route attempts', len(stp), 'players', stp.nfl_id.nunique())

# Games: launch after the snap (all routes) and braking into hitches
pp = pd.read_csv(D + 'player_play.csv', low_memory=False, usecols=['game_id', 'play_id', 'nfl_id', 'route_ran'])
g = pd.read_parquet('data/route_frames.parquet').merge(pp, on=['game_id', 'play_id', 'nfl_id'])
g = g.sort_values(['game_id', 'play_id', 'nfl_id', 'time'])
rows = []
for (gid, play, pid), d in g.groupby(['game_id', 'play_id', 'nfl_id'], sort=False):
    ev = d.event.to_numpy()
    snap = np.flatnonzero(ev == 'ball_snap')
    if len(snap) == 0:
        continue
    st = snap[0]
    s, x, y = d.s.to_numpy(), d.x.to_numpy(), d.y.to_numpy()
    rec = dict(game_id=gid, play_id=play, nfl_id=int(pid), route_ran=d.route_ran.iloc[0])
    la = launch(s, st)
    if la:
        rec.update({'g_' + k: v for k, v in la.items()})
    if rec['route_ran'] == 'HITCH':
        thr = np.flatnonzero(np.isin(ev, ['pass_forward', 'qb_sack', 'run', 'handoff']))
        thr = thr[thr > st]
        end = (thr[0] + 3) if len(thr) else st + 45
        br = braking(s[st:end], x[st:end], y[st:end])
        if br:
            rec.update({'g_' + k: v for k, v in br.items()})
    rows.append(rec)
gr = pd.DataFrame(rows)
gr.to_parquet('data/game_routes_feats.parquet')
print('game routes', len(gr), 'with launch', gr.g_v10.notna().sum(), 'hitch stops', gr.g_peak_decel.notna().sum())
