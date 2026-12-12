"""Reliability of Combine backpedal-transition measures; per-player table."""
import numpy as np, pandas as pd
from scipy import stats
A = pd.read_parquet('analysis/agents/db/combine_bp_attempts.parquet')
F = ['bp_speed', 't_bp', 'plant_acc', 'dip', 'reacc', 'v05', 'v10', 'gain10', 't_trans', 'turn']
Z = A.copy()
for f in F:  # z within drill x turn side
    Z[f] = A.groupby(['drill', 'side'])[f].transform(lambda v: (v - v.mean()) / v.std())
def sb(r): return 2 * r / (1 + r)
rows = []
a45 = Z[Z.drill == 'bp45']
two = a45.groupby('nfl_id').filter(lambda d: len(d) == 2).sort_values(['nfl_id', 'event_id'])
p90 = Z[Z.drill == 'bp90'].groupby('nfl_id')[F].mean()
m45 = a45.groupby('nfl_id')[F].mean()
for f in F:
    w = two.groupby('nfl_id')[f].agg(['first', 'last']).dropna()
    r = stats.pearsonr(w['first'], w['last'])[0]
    rho = stats.spearmanr(w['first'], w['last'])[0]
    j = m45[[f]].join(p90[[f]], rsuffix='_90').dropna()
    rx = stats.pearsonr(j[f], j[f + '_90'])
    rows.append(dict(feature=f, n45=len(w), r_trial=r, rho_trial=rho, SB_45=sb(r), n_cross=len(j), r_45_vs_90=rx[0], p_cross=rx[1]))
R = pd.DataFrame(rows).round(3)
print(R.to_string(index=False))
R.to_csv('analysis/agents/db/combine_reliability.csv', index=False)
P = m45.add_prefix('c45_').join(p90.add_prefix('c90_'), how='outer')
P['n45'] = a45.groupby('nfl_id').size()
P.to_parquet('analysis/agents/db/combine_bp_players.parquet')
print(len(P))
