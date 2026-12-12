"""GATE check 1 (regular season) for the 215-test signal map and the pre-registered specificity test.
analysis/agents/audit/signal_map.py averages game analogues over ALL games in game_player_play.parquet (PRE+REG+POST).
This runs that exact script with one added line (keep REG games only) and writes to analysis/final/gate/, then runs the
exact specificity_test.py on the REG map (game-likeness scores unchanged: Combine-only), plus the post-hoc leave-outs.
Outputs: gate/signal_map_full_reg.csv, gate/signal_map_reg.csv, gate/specificity_reg.json, gate/g3_specificity.txt
"""
import json, re
import numpy as np, pandas as pd
GATE = 'analysis/final/gate/'
src = open('analysis/agents/audit/signal_map.py', encoding='utf-8').read()
old = "G = pd.read_parquet(OUT + 'game_player_play.parquet')\n"
assert old in src
src = src.replace(old, old + "_gm = pd.read_csv(D + 'games.csv'); G = G[G.game_id.isin(set(_gm.loc[_gm.season_type == 'REG', 'game_id']))]\n"
                       "print('GATE: REG-only game plays', len(G))\n")
src = src.replace("S.round(4).to_csv(OUT + 'signal_map_full.csv'", "S.round(4).to_csv('" + GATE + "signal_map_full_reg.csv'")
src = src.replace("OUT + 'signal_map.csv'", "'" + GATE + "signal_map_reg.csv'")
src = src.split("pd.set_option('display.width', 250)")[0]          # skip the long prints
exec(compile(src, 'signal_map_reg', 'exec'), {'__name__': 'sm_reg'})

sp = open('analysis/final/specificity/specificity_test.py', encoding='utf-8').read()
sp = sp.replace("S = pd.read_csv('analysis/agents/audit/signal_map_full.csv')", "S = pd.read_csv('" + GATE + "signal_map_full_reg.csv')")
sp = sp.replace("json.dump(res, open(OUT + 'results.json', 'w')", "json.dump(res, open('" + GATE + "specificity_reg.json', 'w')")
sp = sp.replace("tab.sort_values('GL').to_csv(OUT + 'peak_speed_rows.csv'", "tab.sort_values('GL').to_csv('" + GATE + "peak_speed_rows_reg.csv'")
sp = sp.replace("print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))", "")
ns = {'__name__': 'spec_reg'}
exec(compile(sp, 'specificity_reg', 'exec'), ns)
res, primary, P = ns['res'], ns['primary'], ns['P']
for lab, drop in [('leave out GO', ['WR:GO_ROUTE_RIGHT']), ('leave out GO + FORTY', ['WR:GO_ROUTE_RIGHT', 'FORTY_YARD_DASH:FORTY_YARD_DASH'])]:
    primary(P[~P.drill.isin(drop)], tag='posthoc_' + lab.replace(' ', '_'))
json.dump(res, open(GATE + 'specificity_reg.json', 'w'), indent=2, default=float)

old_map = pd.read_csv('analysis/agents/audit/signal_map_full.csv'); new_map = pd.read_csv(GATE + 'signal_map_full_reg.csv')
m = old_map.merge(new_map, on=['drill', 'measure'], suffixes=('_all', '_reg'))
t = m[m.transfer_r_all.notna()]
with open(GATE + 'g3_specificity.txt', 'w') as f:
    def say(*a):
        s = ' '.join(map(str, a)); print(s); f.write(s + '\n')
    say('Signal map, all games vs REG only (215 tests):')
    say('  tests with transfer r: all %d, REG %d' % (old_map.transfer_r.notna().sum(), new_map.transfer_r.notna().sum()))
    say('  median transfer r: all %.3f, REG %.3f; r(all, REG) across tests %.3f' % (t.transfer_r_all.median(), t.transfer_r_reg.median(), np.corrcoef(t.transfer_r_all, t.transfer_r_reg.fillna(0))[0, 1]))
    say('  BH q < .05: all %d, REG %d; q < .10: all %d, REG %d' % ((old_map.transfer_q < .05).sum(), (new_map.transfer_q < .05).sum(), (old_map.transfer_q < .1).sum(), (new_map.transfer_q < .1).sum()))
    cols = ['drill', 'measure', 'n_transfer', 'transfer_r', 'transfer_lo', 'transfer_hi', 'transfer_p', 'transfer_q', 'delta_R2', 'dR2_lo', 'dR2_hi', 'reliability']
    say('\nREG map, tests with q < .10:'); say(new_map[new_map.transfer_q < .1][cols].round(3).to_string(index=False))
    say('\nKey rows (all games -> REG):')
    for d_, ms in [('WR:GO_ROUTE_RIGHT', 'peak_speed'), ('FORTY_YARD_DASH:FORTY_YARD_DASH', 'peak_speed'), ('WR:GAUNTLET_DRILL', 'peak_speed'),
                   ('DB:BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION', 'peak_acc')]:
        for lab, M in [('all', old_map), ('REG', new_map)]:
            say(f'  {lab:3s} ' + M[(M.drill == d_) & (M.measure == ms)][cols].round(3).to_string(index=False, header=lab == 'all'))
    wr_acc = new_map[new_map.drill.str.startswith('WR:') & (new_map.measure == 'peak_acc') & new_map.transfer_r.notna()]
    say('\nREG: WR route-drill peak_acc transfer r range: %.2f to %.2f (n drills %d, negative %d)' % (wr_acc.transfer_r.min(), wr_acc.transfer_r.max(), len(wr_acc), (wr_acc.transfer_r < 0).sum()))
    say('  most negative:'); say(wr_acc.nsmallest(5, 'transfer_r')[cols].round(3).to_string(index=False))
    say('\nSpecificity test on REG map:')
    say(json.dumps({k: v for k, v in res.items() if not k.endswith('per_measure')}, indent=1, default=lambda v: round(float(v), 4)))
