"""Game Speed Ratio: game top speed as a share of the player's Combine top speed (tracked 40)."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

D = 'data/nfl-big-data-bowl-2027/'
rng = np.random.default_rng(1)
pl = pd.read_csv(D + 'players.csv'); cr = pd.read_csv(D + 'combine_results.csv')
cs = pd.read_csv(D + 'player_career_successes.csv'); gm = pd.read_csv(D + 'games.csv')
f40 = pd.read_parquet('data/combine_forty.parquet')
ctop = f40.groupby('nfl_id').top.max().rename('c_top')
gs = pd.read_parquet('data/game_speed.parquet').drop(columns='season').merge(
    gm[['game_id', 'season', 'season_type', 'week']], on='game_id')
gs = gs[gs.season_type == 'REG'].merge(pl[['nfl_id', 'nfl_position', 'draft_year', 'draft_overall_pick']], on='nfl_id')
gs['year'] = gs.season - gs.draft_year + 1  # 1 = rookie season
gs = gs.join(ctop, on='nfl_id')
GRP = {'WR': 'WR', 'TE': 'TE', 'CB': 'DB', 'FS': 'DB', 'SS': 'DB', 'DB': 'DB', 'DE': 'EDGE', 'OLB': 'EDGE',
       'DT': 'DL', 'NT': 'DL', 'T': 'OL', 'G': 'OL', 'C': 'OL', 'ILB': 'LB', 'MLB': 'LB'}
gs['grp'] = gs.nfl_position.map(GRP)
print('player-games', len(gs), 'players', gs.nfl_id.nunique(), 'with Combine top speed', gs[gs.c_top.notna()].nfl_id.nunique())
print('Combine top speed vs game top speed (season max) by group:')
sm_ = gs.groupby(['nfl_id', 'grp', 'year']).agg(season_top=('game_top', 'max'), c_top=('c_top', 'first'),
                                              games=('game_top', 'size')).reset_index()
for g, d in sm_[sm_.year == 1].dropna().groupby('grp'):
    print(f'  {g:5s} n={len(d):3d} r={np.corrcoef(d.c_top, d.season_top)[0, 1]:+.2f} '
          f'combine={d.c_top.mean():.2f} game={d.season_top.mean():.2f} ratio={np.mean(d.season_top / d.c_top):.2f}')
gs['ratio'] = gs.game_top / gs.c_top
gs.to_parquet('data/game_speed_ratio.parquet')
# Reliability of per-game ratio: split games of a season into halves
def sh(df, col, min_n=6):
    a, b = [], []
    for _, d in df.dropna(subset=[col]).groupby(['nfl_id', 'season']):
        if len(d) < min_n:
            continue
        i = rng.permutation(len(d)); h = len(d) // 2
        a.append(d[col].iloc[i[:h]].mean()); b.append(d[col].iloc[i[h:]].mean())
    r = np.corrcoef(a, b)[0, 1]
    return round(2 * r / (1 + r), 2), len(a)
print('season-level reliability: game_top', sh(gs, 'game_top'), ' ratio', sh(gs, 'ratio'))
print('\nRatio by week in the rookie season (mean of player-games, all groups):')
r1 = gs[(gs.year == 1) & gs.ratio.notna()]
m = smf.mixedlm('ratio ~ C(pd.cut(week, [0, 4, 8, 12, 15, 18]))', r1, groups=r1.nfl_id).fit()
print(m.params.round(4).to_string())
print('\nYear 1 -> year 2 change in ratio (same players):')
s = gs.dropna(subset=['ratio']).groupby(['nfl_id', 'year', 'grp']).ratio.mean().unstack('year')
d = s.dropna(subset=[1, 2]).reset_index()
print(d.groupby('grp')[[1, 2]].mean().round(3).assign(n=d.groupby('grp').size()))
print(f'  all: {d[1].mean():.3f} -> {d[2].mean():.3f}, paired diff {(d[2] - d[1]).mean():+.3f} '
      f'(t={((d[2] - d[1]).mean() / (d[2] - d[1]).std() * np.sqrt(len(d))):.1f}, n={len(d)})')
