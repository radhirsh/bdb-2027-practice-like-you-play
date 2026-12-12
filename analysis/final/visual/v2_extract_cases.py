"""Case-play extraction: two CBs with similar forty times and high vs low Combine Drive.
Writes the tracking frames needed for the schematic + animation to case_frames.parquet (local only)."""
import sys; sys.path.insert(0, 'analysis/final/visual')
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.compute as pcm
from vis_common import *

HI, LO = 56020, 57191          # Darrell Luter (4.46, Combine Drive z +1.8) vs Andru Phillips (4.48, z -0.5)
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id')
cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
LB = pd.read_csv(OUT + 'drive_plus_leaderboard_cb.csv').set_index('nfl_id')
for k in (HI, LO):
    print(pl.display_name[k], 'forty', cr.forty[k], 'pick', pl.draft_overall_pick[k], 'Combine z', round(LB.combine_drive_z[k], 2),
          'DRIVE+', round(LB.drive_plus[k], 3), 'n', LB.n_transitions[k])

# ---- Combine reps: all 45-degree reps of both players (re-detected) ----
c = pd.read_csv(D + 'combine_tracking.csv')
c = c[c.drill_name.isin(DR) & (c.entity_type == 'PLAYER')].sort_values('time')
reps = []
for (ev, pid, dn), d in c[c.nfl_id.isin([HI, LO])].groupby(['event_id', 'nfl_id', 'drill_name']):
    m = combine_measure(d)
    print('combine', pl.display_name[pid], DR[dn], ev, None if m is None else (round(m['v_bp'], 2), round(m['v05'], 2), m['st'], m['b'], m['p']))
    reps.append(d.assign(src='combine', drill=DR[dn]))
C = pd.concat(reps); C['time'] = C.time.astype(str)

# ---- game transitions: pick a clean, representative one per player ----
G = pd.read_parquet('analysis/agents/debate/A/a2_game_doe_plays.parquet')
# Chosen by a matched-pair search over regular-season zone plays: each play's DRIVE+ within ~0.15 of the player's mean,
# and the two plays matched on backpedal speed, backpedal length, turn angle and expected v0.5 (2.76 vs 2.82 yd/s).
PICK = [(HI, 2024010710, 2842), (LO, 2025100504, 1283)]
cand = pd.concat([G[(G.nfl_id == k) & (G.game_id == g) & (G.play_id == p)] for k, g, p in PICK])
cand['expected_v05'] = cand.b_v05 - cand.b_v05_doe
print(cand[['nfl_id', 'game_id', 'play_id', 'b_speed', 'b_len', 'b_turn', 'b_v05', 'expected_v05', 'b_v05_doe', 'cov', 'mz']].round(2).to_string())
parts = []
for yr in sorted(cand.season.unique()):
    t = pc.read_csv(D + f'game_tracking_{yr}.csv', convert_options=pc.ConvertOptions(
        include_columns=['game_id', 'play_id', 'nfl_id', 'time', 'x', 'y', 's', 'o', 'dir', 'event'], column_types={'event': pa.string(), 'time': pa.string()}))
    parts.append(t.filter(pcm.is_in(t['game_id'], pa.array(cand.game_id.unique().tolist(), pa.int64()))).to_pandas()); del t
t = pd.concat(parts)
keys = cand[['game_id', 'play_id']].drop_duplicates()
t = t.merge(keys, on=['game_id', 'play_id'])            # every player on the candidate plays (for context dots)
t['src'] = 'game'
for _, r in cand.iterrows():
    d = t[(t.game_id == r.game_id) & (t.play_id == r.play_id) & (t.nfl_id == r.nfl_id)].sort_values('time')
    m = game_transition(d.x.to_numpy(), d.y.to_numpy(), d.s.to_numpy(), d.o.to_numpy(), d.dir.to_numpy(), d.event.to_numpy())
    print('game', r.nfl_id, r.game_id, r.play_id, 'stored v05', round(r.b_v05, 2), 're-detected', None if m is None else round(m['v05'], 2),
          None if m is None else (m['i'], m['j'], m['p'], m['pf']))
pd.concat([C, t], ignore_index=True).to_parquet(OUT + 'case_frames.parquet')
cand.to_csv(OUT + 'case_candidates.csv', index=False)
