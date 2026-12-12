"""Apply the revision edits to submission/notebook.ipynb (cells are matched by a unique marker string, not by index).
Run once from the project root:  .venv\\Scripts\\python.exe analysis\\final\\revise\\patch_notebook.py
"""
import json
import sys

NB = 'submission/notebook.ipynb'
nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']


def src(c):
    return ''.join(c['source'])


def find(marker):
    hits = [i for i, c in enumerate(cells) if marker in src(c)]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


def setsrc(i, text):
    cells[i]['source'] = text.strip('\n').splitlines(keepends=True)
    if cells[i]['cell_type'] == 'code':
        cells[i]['outputs'] = []; cells[i]['execution_count'] = None


def replace(i, old, new):
    s = src(cells[i])
    assert s.count(old) == 1, (i, old[:60])
    setsrc(i, s.replace(old, new))


def code_cell(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                source=text.strip('\n').splitlines(keepends=True))


def md_cell(text):
    return dict(cell_type='markdown', metadata={}, source=text.strip('\n').splitlines(keepends=True))


if any('ROLE AND FOOTBALL-UNIT CHECKS' in src(c) for c in cells):
    sys.exit('notebook already patched')

# ---------------------------------------------------------------- cell 0: intro, honest sequence, definitions
setsrc(find('companion notebook'), r'''
# Practice Like You Play: the Combine go route predicts NFL play speed beyond the 40

**NFL Big Data Bowl 2027 · companion notebook.** This notebook rebuilds every number and every figure in the write-up from
the raw competition CSVs. It does not use any cached or intermediate files. On Kaggle it finds the competition data under
`/kaggle/input` automatically; elsewhere it looks for `data/nfl-big-data-bowl-2027/`.

**Question.** A receiver's 40-yard dash tells you how fast he is in a straight line from a still start. Does the Combine drill
that *looks most like a game rep* tell teams anything more about how fast he plays on **regular-season** Sundays?

**The order in which things were done (so the p-values can be read honestly).**
1. We ran every Combine drill measure against its game analogue (the signal map, section 5). The go route was the top
   positive test (q .098 of 195). **It was selected after seeing this map.**
2. We then froze one model for it (section 4) and stress-tested it.
3. Only then did we write down a game-likeness score and a pre-registered test of whether game-like drills transfer more
   (section 7). It was written before that test was run, but *after* we knew that the forty and the go route transfer
   well, so it is not independent of the selection.

**Definitions.**
- **Go-Route Speed**: peak speed (yd/s) on the player's fastest Combine `GO_ROUTE_RIGHT` rep.
- **Game top speed (g_top)**: the mean over regular-season games of the player's per-game maximum speed (at least 5 games).
- **PSOE (Play Speed over Expected)**: regular-season route top speed minus the value predicted from forty and weight,
  shrunk toward 0 with empirical Bayes.
- **Game-likeness score**: the mean of z(drill peak / the player's own tracked-40 peak) and z(straight-line run-up before the
  peak), across 43 drills.
- **R75**: the number of reps whose average reaches reliability 0.75 (Spearman-Brown), with a bootstrap CI.
- **Methods**: OLS with HC3 errors and a Freedman-Lane permutation test (10,000); specificity by weighted least squares on
  Fisher-z transfer r with a 10,000-permutation test; Benjamini-Hochberg FDR for the signal map; leave-one-draft-class-out
  prediction.

**Sections.** 1 data · 2 Combine measures · 3 game measures · 4 frozen go-route model, robustness, role controls and
football units · 5 signal map · 6 reps to trust (R75) · 7 pre-registered specificity test · 8 the DB data trap ·
9 where the chain to production breaks · 10 PSOE leaderboard · 11 animation · 12 headline numbers.

Runtime is about 10 minutes on a standard Kaggle CPU session. Peak memory stays under about 6 GB because the game tracking
files are streamed one season at a time with pyarrow and filtered as they are read.

*Data: NFL Big Data Bowl 2027 (CC BY-NC). This notebook only reads the competition data; it does not redistribute it.*
''')

# ---------------------------------------------------------------- cell 1: data path + name suffixes
i = find("_CANDIDATES = ['/kaggle/input/nfl-big-data-bowl-2027/'")
replace(i, """_CANDIDATES = ['/kaggle/input/nfl-big-data-bowl-2027/', os.environ.get('BDB27_DATA', ''),
               'data/nfl-big-data-bowl-2027/', '../data/nfl-big-data-bowl-2027/']
DATA_DIR = next(p for p in _CANDIDATES if p and os.path.exists(os.path.join(p, 'games.csv')))""",
        """def _find_data():
    \"\"\"On Kaggle: the first folder under /kaggle/input that holds the competition CSVs. Elsewhere: a local copy.\"\"\"
    cands = [os.environ.get('BDB27_DATA', '')]
    if os.path.isdir('/kaggle/input'):
        for root, _, files in sorted(os.walk('/kaggle/input')):
            if 'games.csv' in files and 'combine_tracking.csv' in files:
                cands.insert(0, root); break
    cands += ['data/nfl-big-data-bowl-2027/', '../data/nfl-big-data-bowl-2027/']
    return next(p for p in cands if p and os.path.exists(os.path.join(p, 'games.csv')))


DATA_DIR = _find_data()""")
replace(i, "print('Data source:', 'Kaggle input' if D.startswith('/kaggle/') else 'local copy of the competition data')",
        "print('Data source:', D if D.startswith('/kaggle/') else\n"
        "      f'{D} (local copy; on Kaggle the same code resolves to the competition folder under /kaggle/input)')")
replace(i, "def z(v):", """# players.csv omits generational suffixes; restore them for the names shown in figures and tables
NAME_FIX = {'Brian Thomas': 'Brian Thomas Jr.', 'Marvin Mims': 'Marvin Mims Jr.', 'Luther Burden': 'Luther Burden III',
            "Dont'e Thornton": "Dont'e Thornton Jr.", 'Ricky White': 'Ricky White III'}


def z(v):""")

# ---------------------------------------------------------------- cell 3: extra player_play columns
i = find("usecols=['game_id', 'play_id', 'nfl_id', 'route_ran', 'target', 'rec_yards', 'play_description',")
replace(i, "'coverage_assignment', 'team_coverage_man_zone'])",
        "'coverage_assignment', 'team_coverage_man_zone', 'lined_up_position', 'pass_length'])")

# ---------------------------------------------------------------- cell 10/11: honest wording, name fix, sorted index
i = find('**Frozen primary model** (specified before it was run on this sample)')
replace(i, '**Frozen primary model** (specified before it was run on this sample):',
        '**Frozen primary model** (fixed after the go route was picked from the signal map in section 5, and before it was '
        'stress-tested):')
i = find("G = GPP[GPP.nfl_id.isin(WR_IDS)].merge(pp[['game_id', 'play_id', 'nfl_id', 'route_ran', 'rec_yards', 'target',")
replace(i, "'play_description']], on=['game_id', 'play_id', 'nfl_id'], how='left')",
        "'play_description', 'lined_up_position', 'pass_length']], on=['game_id', 'play_id', 'nfl_id'], how='left')")
replace(i, "W['log_pick'] = np.log(W.draft_overall_pick.fillna(260))",
        "W = W.sort_index()                                            # fixed row order (permutation streams)\n"
        "W['display_name'] = W.display_name.replace(NAME_FIX)\n"
        "W['log_pick'] = np.log(W.draft_overall_pick.fillna(260))")

# ---------------------------------------------------------------- new cell after the robustness cell
i = find("print('Data-trap checks:')")
cells.insert(i + 1, md_cell(r'''
### Role controls, football units and the case pair
Game top speed depends on role, so the cell below adds role controls from `player_play` (regular-season routes):
- **slot share**: share of routes lined up as `SLOT_WR`;
- **deep-route share**: share of routes that are GO, POST or CORNER;
- **aDOT**: mean pass length on targets (at least 10 targets).

It also re-defines the outcome within one alignment (per-game max on outside routes only, and on slot routes only).

**Football units.** The SD of Go-Route Speed, what 1 SD buys in game speed, and a **tiebreaker base rate**: across all pairs
of model WRs whose forties are within 0.02 s, how often is the go-route gap large, and how often does the faster go-route
runner play faster? The null comes from shuffling Go-Route Speed across players (5,000 shuffles).

**Case pair (outcome-blind rule):** forties within 0.02 s, weights within 10 lb, same draft class, each with at least 15
regular-season games; take the largest Go-Route Speed gap.
'''))
cells.insert(i + 2, code_cell(r'''
# ROLE AND FOOTBALL-UNIT CHECKS
def fl_ctrl(S_, x, y, ctrl, nperm=10_000, seed=2027):
    """Standardised OLS, HC3 CI/p for x, Freedman-Lane permutation of the HC3 t statistic."""
    S_ = S_.dropna(subset=[x, y] + ctrl)
    B = sm.add_constant(pd.DataFrame({c: z(S_[c]) for c in ctrl}, index=S_.index))
    X = B.copy(); X.insert(1, x, z(S_[x])); yv = z(S_[y])
    f = sm.OLS(yv, X).fit(cov_type='HC3', use_t=True); lo, hi = f.conf_int().loc[x]
    red = sm.OLS(yv, B).fit(); fit_, res_ = red.fittedvalues.to_numpy(), red.resid.to_numpy()
    Xn = X.to_numpy(); A_ = np.linalg.inv(Xn.T @ Xn) @ Xn.T; h = np.einsum('ij,ji->i', Xn, A_)
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(nperm):
        yp = fit_ + rng.permutation(res_); b = A_ @ yp; e = yp - Xn @ b
        cnt += abs(b[1] / np.sqrt(((A_[1] ** 2) * e ** 2 / (1 - h) ** 2).sum())) >= abs(f.tvalues[x])
    return dict(n=len(S_), beta=f.params[x], lo=lo, hi=hi, p=f.pvalues[x], p_perm=(cnt + 1) / (nperm + 1))


fmt2 = lambda o: f"n {o['n']}  beta {o['beta']:+.3f} [{o['lo']:+.3f}, {o['hi']:+.3f}]  p(HC3) {o['p']:.4f}  perm p {o['p_perm']:.4f}"
RTr = RT[RT.nfl_id.isin(S.index)]
ROLE = RTr.groupby('nfl_id').agg(n_routes=('route_ran', 'size'),
                                 slot_share=('lined_up_position', lambda v: np.mean(v == 'SLOT_WR')),
                                 deep_share=('route_ran', lambda v: np.mean(np.isin(v, ['GO', 'POST', 'CORNER']))))
tg_ = RTr[RTr.target == 1].groupby('nfl_id').pass_length.agg(['mean', 'size'])
ROLE['adot'] = tg_['mean'].where(tg_['size'] >= 10)
SR = S.join(ROLE)
for pos_, lab_ in (('WR', 'outside'), ('SLOT_WR', 'slot')):
    q_ = G[G.lined_up_position == pos_].groupby(['nfl_id', 'game_id']).top.agg(['max', 'size'])
    q_ = q_[q_['size'] >= 5].groupby('nfl_id')['max'].agg(['mean', 'size'])
    SR[f'g_top_{lab_}'] = q_['mean'].where(q_['size'] >= 5)
print(f"Role: slot share median {SR.slot_share.median():.2f}; deep share median {SR.deep_share.median():.2f}; "
      f"aDOT median {SR.adot.median():.1f} yd; corr(go, slot) {SR[['go', 'slot_share']].corr().iloc[0, 1]:+.2f}, "
      f"corr(go, deep) {SR[['go', 'deep_share']].corr().iloc[0, 1]:+.2f}")
ROLE_R = {}
for lab_, x_, y_, ctrl_ in (('+ slot share', 'go', 'g_top', BASE + ['slot_share']),
                            ('+ deep-route share', 'go', 'g_top', BASE + ['deep_share']),
                            ('+ aDOT', 'go', 'g_top', BASE + ['adot']),
                            ('+ slot + deep + aDOT', 'go', 'g_top', BASE + ['slot_share', 'deep_share', 'adot']),
                            ('Outcome: outside routes only', 'go', 'g_top_outside', BASE),
                            ('Outcome: slot routes only', 'go', 'g_top_slot', BASE)):
    ROLE_R[lab_] = fl_ctrl(SR, x_, y_, ctrl_); print(f'  {lab_:32s} {fmt2(ROLE_R[lab_])}')

# football units
sd_go = S.go.std(ddof=1)
print(f'\nSD of Go-Route Speed {sd_go:.2f} yd/s; 1 SD (forty and weight fixed) -> {raw_slope * sd_go:+.2f} yd/s = '
      f'{raw_slope * sd_go * 2.04545:+.2f} mph of mean per-game max speed')

# tiebreaker base rate on equal-forty pairs
fo_, go_, gt_ = S.forty.to_numpy(), S.go.to_numpy(), S.g_top.to_numpy()
ii_, jj_ = np.triu_indices(len(S), 1)
eq_ = np.abs(fo_[ii_] - fo_[jj_]) <= 0.02 + 1e-9
pi_, pj_ = ii_[eq_], jj_[eq_]
dgt_ = gt_[pi_] - gt_[pj_]


def conc(dg, thr):
    k = np.abs(dg) >= thr
    return k.sum(), (np.mean(np.sign(dg[k]) == np.sign(dgt_[k])) if k.any() else np.nan)


rng_pair = np.random.default_rng(2027); PAIRS = {}
for thr in (0.0, 0.5, 1.0):
    n_, c_ = conc(go_[pi_] - go_[pj_], thr)
    null_ = []
    for _ in range(5000):
        g2 = rng_pair.permutation(go_); null_.append(conc(g2[pi_] - g2[pj_], thr)[1])
    PAIRS[thr] = dict(n=n_, share=n_ / eq_.sum(), conc=c_, p=(1 + np.sum(np.array(null_) >= c_)) / 5001)
    if n_:
        print(f'Equal-forty pairs ({eq_.sum()}): go gap >= {thr} yd/s in {n_} ({100 * n_ / eq_.sum():.0f}%); faster go-route '
              f'runner plays faster in {100 * c_:.0f}% (shuffle null 50%, one-sided p {PAIRS[thr]["p"]:.4f})')

# case pair by the outcome-blind rule
best_ = None
for a_, b_ in zip(pi_, pj_):
    A_, B_ = S.iloc[a_], S.iloc[b_]
    if (abs(A_.combine_weight - B_.combine_weight) <= 10 and A_.draft_year == B_.draft_year
            and min(A_.n_games, B_.n_games) >= 15 and (best_ is None or abs(A_.go - B_.go) > best_[0])):
        best_ = (abs(A_.go - B_.go), S.index[a_], S.index[b_])
PAIR = tuple(sorted(best_[1:], key=lambda p: -S.go[p]))          # (faster go route, slower go route)
mfull_ = sm.OLS(S.g_top, sm.add_constant(S[['go'] + BASE])).fit()
mbase_ = sm.OLS(S.g_top, sm.add_constant(S[BASE])).fit()
GEXP = {p: float(mbase_.predict(sm.add_constant(S.loc[[p], BASE], has_constant='add')).iloc[0]) for p in PAIR}
pa_, pb_ = S.loc[PAIR[0]], S.loc[PAIR[1]]
pred_gap = float(mfull_.predict(sm.add_constant(S.loc[[PAIR[0]], ['go'] + BASE], has_constant='add')).iloc[0]
                 - mfull_.predict(sm.add_constant(S.loc[[PAIR[1]], ['go'] + BASE], has_constant='add')).iloc[0])
for p in PAIR:
    r_ = S.loc[p]
    print(f'  {r_.display_name} ({int(r_.draft_year)}): forty {r_.forty:.2f}, weight {r_.combine_weight:.0f}, go {r_.go:.2f}, '
          f'g_top {r_.g_top:.2f} over {int(r_.n_games)} games; forty + weight expect {GEXP[p]:.2f}')
print(f'Case pair: go gap {pa_.go - pb_.go:.2f} yd/s -> model-predicted g_top gap {pred_gap:+.2f}; '
      f'observed {pa_.g_top - pb_.g_top:+.2f} yd/s')

# added-variable outliers (large negative game residuals)
Xc_ = sm.add_constant(S[BASE])
AV = pd.DataFrame({'rx': S.go - sm.OLS(S.go, Xc_).fit().fittedvalues, 'ry': S.g_top - sm.OLS(S.g_top, Xc_).fit().fittedvalues})
AV = AV.join(S[['display_name', 'draft_year', 'n_games']]).join(ROLE.n_routes)
AV['routes_pg'] = AV.n_routes / AV.n_games
OUTL = AV[AV.ry < -0.8].sort_values('ry')
print(f'\nLargest negative game residuals (median for all 63: {AV.n_games.median():.0f} games, '
      f'{AV.routes_pg.median():.1f} routes per game):')
display(OUTL.round(2))
ROLE_R['without the low-usage outliers'] = fl_ctrl(S.drop(OUTL.index), 'go', 'g_top', BASE)
print(f"Primary without these {len(OUTL)} WRs: {fmt2(ROLE_R['without the low-usage outliers'])}  {elapsed()}")
'''))

# ---------------------------------------------------------------- figures 1, 4, 5
i = find('ANIM_PAIR = (56056, 57173)')
s = src(cells[i])
s = s.replace("ANIM_PAIR = (56056, 57173)   # Trey Palmer vs Adonai Mitchell: same forty, different Go-Route Speed (re-derived in section 10)\n",
              "ANIM_PAIR = PAIR   # case pair from the outcome-blind rule above (same forty, weight and class)\n")
a = s.index('# Figure 4: added-variable plot'); b = s.index('# Figure 5: robustness forest')
s = s[:a] + r'''# Figure 4: added-variable plot
rx, ry = AV.rx, AV.ry
sl = np.polyfit(rx, ry, 1); xs_ = np.linspace(rx.min(), rx.max(), 50)
fig, ax = plt.subplots(figsize=(9.6, 7.6))
fig.subplots_adjust(left=0.12, right=0.97, top=0.84, bottom=0.17)
ax.axhline(0, color=LGREY, lw=1); ax.axvline(0, color=LGREY, lw=1)
oth = ~AV.index.isin(ANIM_PAIR + tuple(OUTL.index))
ax.scatter(rx[oth], ry[oth], s=60, color=GREY, alpha=.75, edgecolor='white', lw=.8, zorder=3)
ax.scatter(rx[OUTL.index], ry[OUTL.index], s=60, facecolor='white', edgecolor=GREY, lw=1.6, zorder=3)
ax.plot(xs_, np.polyval(sl, xs_), color='black', lw=2.5, zorder=4)
ax.text(xs_[-1], np.polyval(sl, xs_[-1]) + 0.06, f'+{sl[0]:.2f} yd/s game speed\nper +1 yd/s go-route speed', ha='right',
        va='bottom', fontsize=11.5)
for pid, col, off in zip(ANIM_PAIR, (BLUE, ORANGE), ((-0.05, 0.55), (-0.35, 0.62))):
    ax.scatter([rx[pid]], [ry[pid]], s=190, color=col, edgecolor='black', lw=1.2, zorder=5)
    ax.annotate(f'{S.display_name[pid]}', (rx[pid], ry[pid]), xytext=(rx[pid] + off[0], ry[pid] + off[1]), fontsize=12.5,
                color=col, fontweight='bold', ha='center', zorder=6,
                arrowprops=dict(arrowstyle='-', color=col, lw=1.4, shrinkB=7),
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.9))
ax.annotate(f'Hollow: {len(OUTL)} WRs with {int(OUTL.n_games.min())}-{int(OUTL.n_games.max())} games and '
            f'<= {OUTL.routes_pg.max():.0f} routes per game\n(median WR: {AV.n_games.median():.0f} games, '
            f'{AV.routes_pg.median():.0f} routes). Without them: beta '
            f"{ROLE_R['without the low-usage outliers']['beta']:+.2f}, p {ROLE_R['without the low-usage outliers']['p']:.3f}",
            (0.02, 0.03), xycoords='axes fraction', fontsize=10.5, color=DGREY, va='bottom')
ax.set_xlabel('Go-Route Speed beyond what forty + weight predict (yd/s)')
ax.set_ylabel('Game top speed beyond what\nforty + weight predict (yd/s)')
fig.text(0.01, 0.975, 'WRs whose go route beats their forty also play faster in games', fontsize=16, fontweight='bold',
         va='top')
fig.text(0.01, 0.925, f'partial r {prim["pr"]:+.2f} [{pr_lo:+.2f}, {pr_hi:+.2f}], permutation p {p_perm:.4f}, '
         f'n = {len(S)} WRs; one dot per WR', fontsize=12.5, color=DGREY, va='top')
foot(fig, 'regular-season games; both axes are residuals from forty + weight;\ngo route picked post hoc from a 195-test map')
save(fig, 'fig4_added_variable.png')

''' + s[b:]
# fig 1 label offsets for the new pair; fig 5 explicit margins (no clipping)
s = s.replace("ax.text(2.06, r_.g_top + (0.12 if col == BLUE else -0.12), f'{r_.display_name} ({r_.forty:.2f} forty)', color=col,\n            va='center', fontsize=12)",
              "ax.text(2.06, r_.g_top + (0.12 if col == BLUE else -0.12), f'{r_.display_name} ({r_.forty:.2f} forty)', color=col,\n            va='center', fontsize=12, fontweight='bold')")
s = s.replace("foot(fig, 'grey = individual WRs; coloured = animation pair (equal forty); regular-season games only')",
              "foot(fig, 'grey = individual WRs; coloured = case pair (same forty, weight and class); regular-season games only')")
setsrc(i, s)

# ---------------------------------------------------------------- figure 2
i = find('# Figure 2: the signal map')
setsrc(i, r'''
# Figure 2: the signal map
MLAB = {'peak_speed': 'Peak speed', 'v05': 'Speed at 0.5 s', 'v10': 'Speed at 1.0 s', 'peak_acc': 'Peak acceleration',
        'peak_dec': 'Peak deceleration'}
fig, ax = plt.subplots(figsize=(11, 6.9))
fig.subplots_adjust(left=0.17, right=0.97, top=0.85, bottom=0.17)
jit = np.random.default_rng(1)
for i, (mm, lab) in enumerate(MLAB.items()):
    t_ = TESTS[TESTS.measure == mm]
    yj = pd.Series(-i + jit.uniform(-0.22, 0.22, len(t_)), index=t_.index)
    wa = t_.drill.str.startswith('WR:') & (mm == 'peak_acc')
    ax.scatter(t_.transfer_r[~wa], yj[~wa], s=t_.n_transfer[~wa] * 0.6, color=GREY, alpha=.5, edgecolor='white', lw=.6, zorder=2)
    ax.scatter(t_.transfer_r[wa], yj[wa], s=t_.n_transfer[wa] * 0.6, color=ORANGE, alpha=.85, edgecolor='white', lw=.6, zorder=3)
    for k_, r_ in t_.iterrows():
        if r_.drill == 'WR:GO_ROUTE_RIGHT' and mm == 'peak_speed':
            ax.scatter([r_.transfer_r], [yj[k_]], s=r_.n_transfer * 1.6, color=BLUE, zorder=5, edgecolor='black', lw=1)
            ax.annotate(f'WR go route\nr {r_.transfer_r:+.2f}, q {r_.transfer_q:.3f}', (r_.transfer_r, yj[k_]),
                        xytext=(0.45, 0.62), fontsize=12, color=BLUE, fontweight='bold', ha='right',
                        arrowprops=dict(arrowstyle='-', color=BLUE, lw=1.2))
        if r_.drill == 'WR:POST_CORNER_ROUTE_RIGHT' and mm == 'peak_acc':
            ax.annotate(f'WR post-corner\nr {r_.transfer_r:+.2f}', (r_.transfer_r, yj[k_]), xytext=(-0.44, -3.62),
                        fontsize=11, color=ORANGE, ha='left', va='center', arrowprops=dict(arrowstyle='-', color=ORANGE, lw=1))
        if r_.drill == 'DB:BOX_DRILL' and mm == 'peak_acc':
            ax.scatter([r_.transfer_r], [yj[k_]], s=r_.n_transfer * 0.6, facecolor='none', edgecolor='black', lw=1.4, zorder=4)
            ax.annotate(f'DB box drill\nr {r_.transfer_r:+.2f}', (r_.transfer_r, yj[k_]), xytext=(-0.44, -2.45),
                        fontsize=11, color=DGREY, ha='left', va='center', arrowprops=dict(arrowstyle='-', color=DGREY, lw=1))
ax.axvline(0, color='black', lw=1); ax.set_xlim(-0.45, 0.6); ax.set_ylim(-4.6, 0.95)
ax.set_yticks([-i for i in range(len(MLAB))], list(MLAB.values()))
ax.set_xlabel('Partial r with the matching in-game measure (adjusted for position and weight)')
nq = int((TESTS.transfer_q < .10).sum())
fig.text(0.01, 0.975, f'Almost no Combine drill transfers to games; the go route stands out', fontsize=16, fontweight='bold',
         va='top')
fig.text(0.01, 0.925, f'{len(TESTS)} drill-to-game tests, median r {TESTS.transfer_r.median():+.3f}; '
         f'0 at q < .05, {nq} at q < .10. The go route was picked from this map.', fontsize=12.5, color=DGREY, va='top')
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=GREY, ms=9, label='one drill measure (size = players)'),
                   Line2D([], [], marker='o', ls='', color=ORANGE, ms=9,
                          label=f'WR route-drill acceleration ({(wr_acc.transfer_r < 0).sum()} of {len(wr_acc)} below 0)'),
                   Line2D([], [], marker='o', ls='', color=BLUE, mec='black', ms=11, label='WR go route, peak speed')],
          loc='lower right', fontsize=11, frameon=True, framealpha=.95, edgecolor='white')
foot(fig, 'regular-season games; Benjamini-Hochberg false-discovery q values')
save(fig, 'fig2_signal_map.png')
''')

# ---------------------------------------------------------------- pre-registration wording
i = find('The pre-registration was written before any transfer statistic was computed for this test.')
replace(i, 'The pre-registration was written before any transfer statistic was computed for this test. It is reproduced below without\nchanges.',
        '**When it was written.** The pre-registration was written *after* the signal map (section 5) had pointed us to the go\n'
        'route, so we already knew that the forty and the go route transfer well. It was written *before* the game-likeness\n'
        'scores were computed and before this test was run. Because two known high-transfer drills sit at the game-like end, the\n'
        'post hoc leave-out rows below (without the go route; without the go route and the forty) are the fair check.\n'
        'The text is reproduced below without changes.')

# ---------------------------------------------------------------- DRIVE+ reliability: seeded, 200 split-halves
i = find('rr_ = np.mean(rs_)')
replace(i, "rs_ = []\nfor _ in range(20):", "rs_ = []; rng_rel = np.random.default_rng(2027)\nfor _ in range(200):")
replace(i, "v = g.doe05.to_numpy(); i = rng_db.permutation(len(v)); h = len(v) // 2",
        "v = g.doe05.to_numpy(); i = rng_rel.permutation(len(v)); h = len(v) // 2")
replace(i, "print(f'DRIVE+ game reliability (split-half, Spearman-Brown): {2 * rr_ / (1 + rr_):.2f}.",
        "print(f'DRIVE+ game reliability (mean of 200 random split-halves, Spearman-Brown): {2 * rr_ / (1 + rr_):.2f}, '\n"
        "      f'range over splits {2 * min(rs_) / (1 + min(rs_)):.2f}-{2 * max(rs_) / (1 + max(rs_)):.2f}.")

# ---------------------------------------------------------------- figure 6 label
i = find('# Figure 6: DB panel')
replace(i, "a2.set_yticks([-k_ - (0.6 if t == PR else 0) for k_, (s, t) in enumerate(lab_)],\n              [f'{s}' for s, t in lab_], fontsize=11.5)",
        "a2.set_yticks([-k_ - (0.6 if t == PR else 0) for k_, (s, t) in enumerate(lab_)],\n"
        "              [('Excluding 2024 BP45 clips\\n(2024 DBs keep their BP90 rep)' if (t == PR and 'Excl' in s) else s)\n"
        "               for s, t in lab_], fontsize=11.5)")
replace(i, "foot(fig, 'regular-season games; DBs with >= 30 backpedal transitions; controls: position (CB/S) + weight')",
        "foot(fig, 'regular-season games; DBs with >= 30 backpedal transitions; controls: position (CB/S) + weight. Combine Drive '\n"
        "          'averages BP45 and BP90, so dropping 2024 BP45 clips keeps all 71 DBs; backpedal speed uses BP45 only (n 44)')")
replace(i, "fig.tight_layout(rect=(0, 0.03, 1, 0.95)); save(fig, 'fig6_db_panel.png')",
        "fig.tight_layout(rect=(0, 0.04, 1, 0.95)); save(fig, 'fig6_db_panel.png')")

# ---------------------------------------------------------------- figure 7: no clipping
i = find('# Figure 7: where the chain breaks')
s = src(cells[i])
a = s.index('# Figure 7: where the chain breaks')
s = s[:a] + r'''# Figure 7: where the chain breaks
fig, ax = plt.subplots(figsize=(12, 0.55 * len(CHR) + 2.8))
fig.subplots_adjust(left=0.36, right=0.80, top=0.84, bottom=0.14)
for k_, r_ in CHR.iloc[::-1].reset_index(drop=True).iterrows():
    ok1 = r_.lo > 0 or r_.hi < 0
    col = BLUE if (ok1 and r_.link == 'Link 1') else (ORANGE if ok1 else GREY)
    ax.plot([r_.lo, r_.hi], [k_, k_], color=col, lw=2.5)
    ax.plot(r_.beta, k_, 'o', color=col, ms=9, mfc=col if ok1 else 'white', mew=2)
    ax.text(1.03, k_, f'{r_.beta:+.2f}  p ' + ('< .001' if r_.p < .001 else f'{r_.p:.3f}') + f'  n {r_.n}',
            transform=ax.get_yaxis_transform(), va='center', fontsize=11, color=DGREY)
ax.set_yticks(range(len(CHR)), [l.replace('Go-Route Speed → route', 'Go-Route Speed → route').replace(' (| forty)', ' | forty')
                                for l in CHR.label.iloc[::-1]], fontsize=12)
ax.axvline(0, color='black', lw=1); ax.set_xlim(-0.75, 0.85); ax.set_xticks([-0.5, 0, 0.5])
ax.set_xlabel('Standardised beta (95% CI, HC3); controls: weight (+ listed)')
fig.text(0.01, 0.975, 'Go-Route Speed reaches game speed (blue); the link to production\n'
         'does not survive once opportunity is controlled', fontsize=16, fontweight='bold', va='top')
foot(fig, 'regular season; WRs with >= 50 routes; hollow = CI includes 0; orange = raw link driven by opportunity')
save(fig, 'fig7_chain.png')
'''
setsrc(i, s)

# ---------------------------------------------------------------- table 1
i = find('# Table 1 (rendered as an image for the write-up)')
s = src(cells[i])
a = s.index('# Table 1 (rendered as an image for the write-up)')
s = s[:a] + r'''# Table 1 (rendered as an image for the write-up)
L = L.assign(rank=np.arange(1, len(L) + 1))
show_ = pd.concat([L.head(10), L.tail(5)])
cells = [[str(r_['rank']), r_.display_name, str(int(r_.draft_year)), f'{r_.psoe:+.2f}', f'[{r_.lo80:+.2f}, {r_.hi80:+.2f}]',
          f'{r_.go:.2f}', f'{r_.forty:.2f}', 'UDFA' if pd.isna(r_.draft_overall_pick) else str(int(r_.draft_overall_pick)),
          str(int(r_.games))] for _, r_ in show_.iterrows()]
cells = [[c.replace('-', '−') if k_ != 1 else c for k_, c in enumerate(row_)] for row_ in cells]
tcols = ['Rank', 'WR', 'Class', 'PSOE\n(yd/s)', '80% interval', 'Go-Route\nSpeed', 'Forty', 'Pick', 'Games']
fig, ax = plt.subplots(figsize=(12.5, 8.4)); ax.axis('off')
fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.10)
disp_ = cells[:10] + [['', '…'] + [''] * 7] + cells[10:]
tb = ax.table(cellText=disp_, colLabels=tcols, loc='upper center',
              cellLoc='center', colWidths=[0.06, 0.22, 0.07, 0.09, 0.16, 0.10, 0.08, 0.08, 0.08])
tb.auto_set_font_size(False); tb.set_fontsize(12.5); tb.scale(1, 1.75)
for (r_, c_), cell in tb.get_celld().items():
    cell.set_edgecolor('white')
    if r_ == 0:
        cell.set_facecolor(DGREY); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
        cell.set_height(cell.get_height() * 1.4)
    else:
        cell.set_facecolor('#F2F2F2' if r_ % 2 else 'white')
        if disp_[r_ - 1][1] in {S.display_name[p] for p in PAIR}:
            cell.get_text().set_fontweight('bold')
    if c_ == 1 and r_ > 0:
        cell.get_text().set_ha('left'); cell._loc = 'left'
fig.text(0.01, 0.975, 'Play Speed over Expected (PSOE): who plays faster than his forty and weight predict', fontsize=16,
         fontweight='bold', va='top')
fig.text(0.01, 0.93, f'Top 10 and bottom 5 of the {len(L)} WRs with a Combine go rep and at least {MIN_GAMES_TABLE} games '
         f'({len(Q)} WRs have a PSOE). Shrunk toward 0;\nwhere 80% intervals overlap, the order is not meaningful. '
         f'Low PSOE is a prompt to check injury and role, not a verdict.', fontsize=12, color=DGREY, va='top')
foot(fig, f'regular-season games with >= {MIN_ROUTES} routes; empirical-Bayes shrinkage; PSOE does not predict receiving '
          'production')
save(fig, 'table1_psoe_leaderboard.png')
'''
setsrc(i, s)

# ---------------------------------------------------------------- animation
i = find('## 11. Animation: same forty, different go route')
setsrc(i, r'''
## 11. Animation: same forty, different go route, different season
The pair comes from the outcome-blind rule in section 4 (forties within 0.02 s, weights within 10 lb, same draft class,
at least 15 regular-season games each, largest Go-Route Speed gap).

- **Top:** each player's fastest Combine go rep, from his first step. The hollow ghost replays the rep at the Go-Route Speed
  his forty and weight predict. The label is his peak speed so far.
- **Bottom:** his regular-season season, one dot per game at that game's max speed, added in game order. The dashed line is
  the game top speed his forty and weight predict; the bar is his running season mean. The claim is a season-level claim,
  so this panel shows the season, not a single play.
''')
i = find('C_ = W[W.go.notna() & W.forty.notna() & (W.n_games >= 30) & (W.n_go >= 10)]')
setsrc(i, r'''
go_exp_mod = sm.OLS(S.go, sm.add_constant(S[BASE])).fit()
gm_ = gm.set_index('game_id')[['season', 'week']]
TRACKS = []
for pid, col in zip(PAIR, (BLUE, ORANGE)):
    r_ = S.loc[pid]
    cd = ct[(ct.event_id == r_.go_event_id) & (ct.nfl_id == pid) & (ct.drill_name == 'GO_ROUTE_RIGHT')]
    s3 = sm3(cd.s.to_numpy(float)); a0 = int(np.flatnonzero(s3 > 0.5)[0])
    xs, ys = sm3(cd.x.to_numpy(float))[a0:], sm3(cd.y.to_numpy(float))[a0:]
    dc = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
    gmx = G[G.nfl_id == pid].groupby('game_id').top.max().rename('gmax').to_frame().join(gm_).sort_values(['season', 'week'])
    TRACKS.append(dict(pid=pid, name=r_.display_name, col=col, forty=r_.forty, go=r_.go, g_top=r_.g_top, comb=dc,
                       comb_s=s3[a0:], f_comb=float(go_exp_mod.predict(sm.add_constant(S.loc[[pid], BASE],
                                                                                         has_constant='add')).iloc[0]) / r_.go,
                       games=gmx.gmax.to_numpy(), g_exp=GEXP[pid]))
    assert abs(gmx.gmax.mean() - r_.g_top) < 1e-9

T_C = 56                                   # Combine rep frames (5.6 s at 10 Hz)
N_F = T_C + 25
fig = plt.figure(figsize=(10.5, 7.4))
axc = fig.add_axes([0.20, 0.60, 0.76, 0.24]); axg = fig.add_axes([0.20, 0.13, 0.76, 0.32])
xmax = max(t['comb'][min(T_C, len(t['comb'])) - 1] for t in TRACKS) * 1.1
axc.set_xlim(0, xmax); axc.set_ylim(-0.6, 1.6)
axc.set_yticks([1, 0], [t['name'] for t in TRACKS], fontsize=12.5)
axc.set_xlabel('Distance along his path (yd)', fontsize=11.5)
axc.set_title('Combine go route: hollow ghost = the speed his forty + weight predict', loc='left', fontsize=13)
gx_lo = min(t['games'].min() for t in TRACKS) - 0.2; gx_hi = max(t['games'].max() for t in TRACKS) + 0.2
axg.set_xlim(gx_lo, gx_hi); axg.set_ylim(-0.6, 1.6)
axg.set_yticks([1, 0], [t['name'] for t in TRACKS], fontsize=12.5)
axg.set_xlabel('Max speed in a regular-season game (yd/s)', fontsize=11.5)
axg.set_title('NFL regular season: one dot per game; dashed = forty + weight prediction; bar = season mean', loc='left',
              fontsize=13)
for ax_ in (axc, axg):
    ax_.spines['left'].set_visible(False); ax_.tick_params(axis='y', length=0)
ART = []
jit_ = np.random.default_rng(5)
for lane, t in zip((1, 0), TRACKS):
    axc.axhline(lane, color=LGREY, lw=7, zorder=0)
    axg.plot([t['g_exp']] * 2, [lane - 0.42, lane + 0.42], color='black', ls='--', lw=1.8, zorder=4)
    dot, = axc.plot([], [], 'o', color=t['col'], ms=15, zorder=4)
    ghost, = axc.plot([], [], 'o', mfc='white', mec=t['col'], mew=2.5, ms=15, zorder=3)
    trail, = axc.plot([], [], color=t['col'], lw=3, alpha=.6, zorder=2)
    lab = axc.text(0, lane + 0.42, '', fontsize=11.5, color=t['col'], fontweight='bold')
    gd = axg.scatter([], [], s=34, color=t['col'], alpha=.55, edgecolor='white', lw=.5, zorder=2)
    gbar, = axg.plot([], [], color=t['col'], lw=5, zorder=5, solid_capstyle='butt')
    glab = axg.text(gx_hi, lane + 0.47, '', fontsize=11.5, color=t['col'], fontweight='bold', ha='right')
    yj_ = lane + jit_.uniform(-0.25, 0.25, len(t['games']))
    ART.append((t, lane, dot, ghost, trail, lab, gd, gbar, glab, yj_))
fig.text(0.01, 0.975, f"Same forty ({TRACKS[0]['forty']:.2f} vs {TRACKS[1]['forty']:.2f}), {TRACKS[0]['go'] - TRACKS[1]['go']:.1f} "
         f"yd/s apart on the Combine go route,\n{TRACKS[0]['g_top'] - TRACKS[1]['g_top']:.1f} yd/s apart in season game speed "
         f"(the model predicts {pred_gap:.1f})", fontsize=15, fontweight='bold', va='top')
fig.text(0.01, 0.01, SRC + ' | pair chosen by an outcome-blind rule: same forty, weight within 10 lb, same class', fontsize=9.5,
         color=DGREY)


def draw(f):
    fc = min(f, T_C - 1)
    for t, lane, dot, ghost, trail, lab, gd, gbar, glab, yj_ in ART:
        d_ = np.r_[t['comb'], np.full(T_C, t['comb'][-1])][:T_C]
        s_ = np.r_[t['comb_s'], np.full(T_C, t['comb_s'][-1])][:T_C]
        dot.set_data([d_[fc]], [lane]); ghost.set_data([t['f_comb'] * d_[fc]], [lane])
        trail.set_data(d_[:fc + 1], np.full(fc + 1, lane))
        lab.set_position((d_[fc], lane + 0.42)); lab.set_text(f'peak {s_[:fc + 1].max():.1f} yd/s')
        k = int(np.ceil(len(t['games']) * min(f + 1, T_C) / T_C))
        gd.set_offsets(np.column_stack([t['games'][:k], yj_[:k]]))
        m_k = t['games'][:k].mean()
        gbar.set_data([m_k, m_k], [lane - 0.42, lane + 0.42])
        glab.set_text(f'{k} games: mean {m_k:.2f} (forty + weight predict {t["g_exp"]:.2f})')
    return []


ani = animation.FuncAnimation(fig, draw, frames=N_F, interval=100, blit=False)
ani.save(FIG + 'anim_goroute.gif', writer=animation.PillowWriter(fps=10), dpi=80)
draw(N_F - 1); fig.savefig(FIG + 'anim_goroute_keyframe.png', dpi=120)
plt.close(fig)
for t in TRACKS:
    print(f"{t['name']}: forty {t['forty']:.2f}, Go-Route Speed {t['go']:.2f}; season game top speed {t['g_top']:.2f} over "
          f"{len(t['games'])} games (forty + weight predict {t['g_exp']:.2f}); PSOE {Q.psoe.get(t['pid'], np.nan):+.2f}")
display(Image(filename=FIG + 'anim_goroute.gif'))
''')

# ---------------------------------------------------------------- headline numbers
i = find("('Chain: route top -> YPRR, raw | + routes/game'")
replace(i, "    ('Chain: route top -> YPRR, raw | + routes/game',",
        "    ('Role controls (slot + deep + aDOT): beta, p, perm p', f\"{ROLE_R['+ slot + deep + aDOT']['beta']:+.3f}, \"\n"
        "                                                        f\"{ROLE_R['+ slot + deep + aDOT']['p']:.4f}, {ROLE_R['+ slot + deep + aDOT']['p_perm']:.4f}\"),\n"
        "    ('Outside routes only: beta, p', f\"{ROLE_R['Outcome: outside routes only']['beta']:+.3f}, {ROLE_R['Outcome: outside routes only']['p']:.3f}\"),\n"
        "    ('Equal-forty pairs, go gap >= 0.5: share, concordance, p', f\"{100 * PAIRS[0.5]['share']:.0f}%, {100 * PAIRS[0.5]['conc']:.0f}%, {PAIRS[0.5]['p']:.4f}\"),\n"
        "    ('1 SD Go-Route Speed -> game speed', f'{sd_go:.2f} yd/s -> {raw_slope * sd_go:+.2f} yd/s ({raw_slope * sd_go * 2.04545:+.2f} mph)'),\n"
        "    ('Chain: route top -> YPRR, raw | + routes/game',")

# ---------------------------------------------------------------- limitations
i = find('## Limitations, and what this notebook does not claim')
replace(i, '- **Sample.**', '- **Role.** Slot share, deep-route share and aDOT do not explain the effect (section 4), but on outside routes alone\n'
        '  the estimate is smaller and not significant, and on slot routes alone it is null. Scheme and quarterback are not modelled.\n'
        '- **Sample.**')

json.dump(nb, open(NB, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('patched', NB, len(cells), 'cells')
