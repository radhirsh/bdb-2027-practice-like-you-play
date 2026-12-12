"""Revision 3 (judge fixes): Fig 3 wording + no-forty fit, Fig 7 footer/title/CIs, Table 1 dagger column, new animation
bottom panel (per-game-max GO rep + per-game max strip), selection-numbers cell. Cell sources live in r3_*_cell.py."""
import json
NB = 'submission/notebook.ipynb'
R = 'analysis/final/revise/'
nb = json.load(open(NB, encoding='utf-8')); cells = nb['cells']
src = lambda c: ''.join(c['source'])
lines = lambda s: s.splitlines(keepends=True)


def find(start):
    h = [i for i, c in enumerate(cells) if src(c).startswith(start)]
    assert len(h) == 1, start; return h[0]


def setcode(start, f):
    cells[find(start)]['source'] = lines(open(R + f, encoding='utf-8').read().rstrip('\n'))


setcode('# Figure 3: the specificity test', 'r3_fig3_cell.py')
setcode("CH = W[['go', 'forty', 'combine_weight', 'g_top', 'log_pick']]", 'r3_fig7_cell.py')
setcode('MIN_ROUTES, MIN_GAMES_TABLE', 'r3_table1_cell.py')
setcode('# ANIMATION:', 'r3_anim_cell.py')
i = find('## 11. Animation')
cells[i]['source'] = lines("""## 11. Animation: same forty, different go route, different season
The pair comes from the outcome-blind rule in section 4 (forties within 0.02 s, weights within 10 lb, same draft class,
at least 15 regular-season games each, largest Go-Route Speed gap). It is an illustration; the evidence is the base rate.

- **Top:** each player's fastest Combine go rep on a field, from his first step (x/y tracking; x is the long axis).
- **Bottom:** for each player, the regular-season play on which he reached a *season-typical* per-game max: among the plays
  that set his max speed for their game, the GO routes with a clean vertical stem (within 4 yd of the starting lane from
  the snap to the peak), the one whose top speed is closest to his season game speed g_top (the mean of his per-game
  maxima). It is drawn as yards downfield from the snap (direction of play taken from the x displacement, since the data
  have no play-direction column). Both reps are cut at the shorter play's length so they share one clock.
- **Right:** every regular-season game's max speed for both players; the bar is g_top, the dashed line the forty + weight
  expectation, the ring the play shown.
- **Hollow ghost:** the same path at the speed his forty and weight predict: on the Combine rep, the expected Go-Route Speed;
  in the NFL rep, his expected season game speed (path progress scaled by expected / this rep's top).""")
j = find('# Football-use facts')
sel_md = {'cell_type': 'markdown', 'metadata': {}, 'source': lines(
    """**Selection.** Who has a Combine go rep, who reaches the frozen model, and whether that relates to draft pick (undrafted
WRs counted separately). Also: Go-Route Speed vs the class-FE PSOE, and the share of per-game maxima set on routes with
no catch.""")}
sel_code = {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': lines(open(R + 'r3_selection_cell.py', encoding='utf-8').read().rstrip('\n'))}
if not any(src(c).startswith('# SELECTION:') for c in cells):
    cells[j + 1:j + 1] = [sel_md, sel_code]
else:
    setcode('# SELECTION:', 'r3_selection_cell.py')
json.dump(nb, open(NB, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('ok', len(cells))
