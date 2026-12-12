"""GATE check 4: are repeat 'attempt' rows genuine personal repeats?
Drills: FORTY_YARD_DASH, GO_ROUTE_RIGHT, BACK_PEDAL_AND_TRANSITION_45 (BP45), WR GAUNTLET_DRILL.
For each player x drill with >= 2 events: gap between consecutive event starts, same drill name, direction of travel
(sign of net dx and dy; for BP45 the break side), raw 'attempt' column values, and how many players share an event.
Output: analysis/final/gate/g4_attempts.txt, g4_attempt_pairs.csv
"""
import numpy as np, pandas as pd
D = 'data/nfl-big-data-bowl-2027/'; OUT = 'analysis/final/gate/'
DR = ['FORTY_YARD_DASH', 'GO_ROUTE_RIGHT', 'BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION', 'GAUNTLET_DRILL',
      'BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL']
ct = pd.read_csv(D + 'combine_tracking.csv', usecols=['draft_year', 'event_id', 'nfl_id', 'entity_type', 'time',
                 'drill_type', 'drill_name', 'attempt', 'x', 'y', 's'])
ct = ct[ct.drill_name.isin(DR) & (ct.entity_type == 'PLAYER')]
ct['time'] = pd.to_datetime(ct.time)
log = open(OUT + 'g4_attempts.txt', 'w')
def say(*a):
    s = ' '.join(map(str, a)); print(s); log.write(s + '\n')
# players per event (a station artefact would show multiple nfl_ids per event_id)
ppe = ct.groupby('event_id').nfl_id.nunique()
say('players per event_id:', ppe.value_counts().to_dict())
E = ct.sort_values('time').groupby(['event_id', 'nfl_id', 'drill_type', 'drill_name']).agg(
    year=('draft_year', 'first'), t0=('time', 'first'), t1=('time', 'last'), attempt=('attempt', 'first'),
    n_att_vals=('attempt', 'nunique'), x0=('x', 'first'), x1=('x', 'last'), y0=('y', 'first'), y1=('y', 'last'),
    smax=('s', 'max')).reset_index()
E['dur'] = (E.t1 - E.t0).dt.total_seconds()
E['dx'] = E.x1 - E.x0; E['dy'] = E.y1 - E.y0
E['dirx'] = np.sign(E.dx); E['diry'] = np.sign(E.dy)
say('events with >1 attempt value inside one event:', int((E.n_att_vals > 1).sum()))
rows = []
for (dt, dn), d in E.groupby(['drill_type', 'drill_name']):
    say(f'\n=== {dt} / {dn} ===')
    say('  events', len(d), '| players', d.nfl_id.nunique(), '| events per player', d.groupby('nfl_id').size().value_counts().sort_index().to_dict())
    say('  raw attempt values:', d.attempt.value_counts().sort_index().head(15).to_dict())
    say('  median clip duration by year:', d.groupby('year').dur.median().round(2).to_dict())
    for pid, g in d.sort_values('t0').groupby('nfl_id'):
        if len(g) < 2: continue
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            a, b = g.iloc[i - 1], g.iloc[i]
            rows.append(dict(drill=dn, drill_type=dt, nfl_id=pid, year=a.year, rep=i + 1, att_a=a.attempt, att_b=b.attempt,
                             gap_min=(b.t0 - a.t0).total_seconds() / 60, same_dirx=a.dirx == b.dirx, same_diry=a.diry == b.diry,
                             dx_a=a.dx, dx_b=b.dx, dy_a=a.dy, dy_b=b.dy, dur_a=a.dur, dur_b=b.dur, smax_a=a.smax, smax_b=b.smax))
R = pd.DataFrame(rows)
R.to_csv(OUT + 'g4_attempt_pairs.csv', index=False)
for (dt, dn), r in R.groupby(['drill_type', 'drill']):
    say(f'\n--- consecutive pairs {dt}/{dn}: n={len(r)} players={r.nfl_id.nunique()}')
    say('  gap minutes: min {:.2f} p10 {:.2f} median {:.2f} p90 {:.2f} max {:.1f}'.format(*r.gap_min.quantile([0, .1, .5, .9, 1])))
    say('  share gap < 0.5 min: {:.3f}; share gap > 120 min (different session/day): {:.3f}'.format((r.gap_min < .5).mean(), (r.gap_min > 120).mean()))
    say('  same x-direction {:.3f}; same y-direction {:.3f}'.format(r.same_dirx.mean(), r.same_diry.mean()))
    say('  raw attempt pairs (a->b) top:', r.groupby(['att_a', 'att_b']).size().sort_values(ascending=False).head(8).to_dict())
    say('  by year: ', r.groupby('year').agg(n=('gap_min', 'size'), gap_med=('gap_min', 'median'), samex=('same_dirx', 'mean'),
                                             samey=('same_diry', 'mean')).round(2).to_dict('index'))
# BP45 break side (from combine_bp attempts)
A = pd.read_parquet('analysis/agents/db/combine_bp_attempts.parquet')
a45 = A[A.drill == 'bp45']
sides = a45.groupby('nfl_id').side.agg(lambda v: tuple(sorted(v)))
say('\nBP45 measured attempts per player and break sides:', sides.value_counts().to_dict())
log.close()
