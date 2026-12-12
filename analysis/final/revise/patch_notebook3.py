"""Revision 2 notebook patch (judge fixes): class-centred tiebreaker base rate, top-3 rule pairs, football units on a
vertical stem, ball-timing check of the Combine go route, compact robustness forest, Fig 2/3/6 polish, chain with the
frozen controls and draft slot, class-fixed-effect PSOE + cropped Table 1, field animation, headline numbers.
Run from the project root. A copy of the notebook before this patch is saved as notebook_before_revision2.ipynb."""
import json, shutil
NB = 'submission/notebook.ipynb'
shutil.copy(NB, 'analysis/final/revise/notebook_before_revision2.ipynb')
nb = json.load(open(NB, encoding='utf-8')); cells = nb['cells']
src = lambda c: ''.join(c['source'])


def find(m):
    h = [i for i, c in enumerate(cells) if m in src(c)]; assert len(h) == 1, (m, h); return h[0]


def rep(i, old, new, count=1):
    s = src(cells[i]); assert s.count(old) == count, (i, old[:80], s.count(old))
    cells[i]['source'] = s.replace(old, new).splitlines(keepends=True)


def setsrc(i, s):
    cells[i]['source'] = s.splitlines(keepends=True)


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.splitlines(keepends=True)}


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.splitlines(keepends=True)}


# ---------------------------------------------------------------- intro
i = find('# Practice Like You Play: the Combine go route predicts NFL play speed beyond the 40')
rep(i, '# Practice Like You Play: the Combine go route predicts NFL play speed beyond the 40',
    "# Practice Like You Play: the Combine go route says something about NFL play speed that the 40 doesn't")
rep(i, '**Sections.** 1 data · 2 Combine measures · 3 game measures · 4 frozen go-route model, robustness, role controls and\nfootball units · 5 signal map',
    '**Sections.** 1 data · 2 Combine measures · 3 game measures · 4 frozen go-route model, robustness, role controls,\nfootball units and the ball-timing check · 5 signal map')
rep(i, '- **Methods**: OLS with HC3 errors and a Freedman-Lane permutation test (10,000); specificity by weighted least squares on\n  Fisher-z transfer r with a 10,000-permutation test; Benjamini-Hochberg FDR for the signal map; leave-one-draft-class-out\n  prediction.',
    '- **Methods**: OLS with HC3 errors and a Freedman-Lane permutation test (10,000); specificity by weighted least squares on\n  Fisher-z transfer r with a 10,000-permutation test; Benjamini-Hochberg FDR for the signal map; leave-one-draft-class-out\n  prediction.\n\n**Strength of evidence, in one line.** The go-route effect is an in-sample signal found by searching 195 tests; it is not\nyet validated out of sample (leave-one-class-out prediction gain +6.6%, 95% CI −18.5% to +29.5%).')

# ---------------------------------------------------------------- section 4 markdown + role cell additions
i = find('### Role controls, football units and the case pair')
rep(i, "**Case pair (outcome-blind rule):** forties within 0.02 s, weights within 10 lb, same draft class, each with at least 15\nregular-season games; take the largest Go-Route Speed gap.",
    "The base rate is repeated with Go-Route Speed and game speed **centred within draft class**, and on same-class pairs only,\nbecause the 2024 class reads slower in games.\n\n**What 0.17 yd/s means on a vertical stem:** the QB's snap-to-throw time on regular-season plays where a tracked WR ran a GO\nroute (`dropback_duration` is recorded on the offensive-line rows of `player_play`).\n\n**Case pairs (outcome-blind rule):** forties within 0.02 s, weights within 10 lb, same draft class, each with at least 15\nregular-season games; ranked by Go-Route Speed gap. The top three are printed; the first is the animation pair.")
i = find('# ROLE AND FOOTBALL-UNIT CHECKS')
rep(i, "# added-variable outliers (large negative game residuals)",
    """# is the base rate a draft-class artefact? (class-centred go and game speed; same-class pairs only)
cl_ = SS.draft_year.to_numpy()
goc_ = go_ - pd.Series(go_).groupby(cl_).transform('mean').to_numpy()
gtc_ = gt_ - pd.Series(gt_).groupby(cl_).transform('mean').to_numpy()
rng_cc = np.random.default_rng(2027); PAIRS_CC = {}
for lab, gv, tv, sub in (('class-centred go + game speed', goc_, gtc_, np.ones(len(pi_), bool)),
                         ('raw, same-class pairs only', go_, gt_, cl_[pi_] == cl_[pj_])):
    a_, b_ = pi_[sub], pj_[sub]
    dt2_ = tv[a_] - tv[b_]
    for thr in (0.0, 0.5):
        k = np.abs(gv[a_] - gv[b_]) >= thr
        c = np.mean(np.sign((gv[a_] - gv[b_])[k]) == np.sign(dt2_[k]))
        nul = []
        for _ in range(5000):
            g2 = rng_cc.permutation(gv); kk = np.abs(g2[a_] - g2[b_]) >= thr
            nul.append(np.mean(np.sign((g2[a_] - g2[b_])[kk]) == np.sign(dt2_[kk])) if kk.any() else np.nan)
        PAIRS_CC[(lab, thr)] = dict(n=int(k.sum()), conc=c, p=(1 + np.nansum(np.array(nul) >= c)) / 5001)
        print(f'Equal-forty pairs, {lab}: go gap >= {thr} in {k.sum()} pairs; faster go-route runner plays faster in '
              f'{100 * c:.0f}% (one-sided p {PAIRS_CC[(lab, thr)]["p"]:.4f})')

# the rule's top three pairs (base rate for the case pair, not an anecdote)
pred_ = mfull_.fittedvalues
RULE = []
for a_, b_ in zip(pi_, pj_):
    A_, B_ = SS.iloc[a_], SS.iloc[b_]
    if abs(A_.combine_weight - B_.combine_weight) <= 10 and A_.draft_year == B_.draft_year and min(A_.n_games, B_.n_games) >= 15:
        f_, s_ = (SS.index[a_], SS.index[b_]) if A_.go >= B_.go else (SS.index[b_], SS.index[a_])
        RULE.append(dict(faster=SS.display_name[f_], slower=SS.display_name[s_], cls=int(SS.draft_year[f_]),
                         picks=f"{SS.draft_overall_pick[f_]:.0f} vs {SS.draft_overall_pick[s_]:.0f}",
                         go_gap=SS.go[f_] - SS.go[s_], pred_gap=pred_[f_] - pred_[s_], obs_gap=SS.g_top[f_] - SS.g_top[s_]))
RULE = pd.DataFrame(RULE).sort_values('go_gap', ascending=False).reset_index(drop=True)
print(f'\\nPairs meeting the case-pair rule: {len(RULE)}; the faster go-route runner plays faster in '
      f'{(RULE.obs_gap > 0).sum()} of {len(RULE)} (most gaps are small). Top three by go-route gap:')
display(RULE.head(3).round(2))

# football units on a vertical stem: snap-to-throw time on GO routes
ppd_ = pd.read_csv(D + 'player_play.csv', low_memory=False,
                   usecols=['game_id', 'play_id', 'nfl_id', 'route_ran', 'target', 'dropback_duration'])
ppd_ = ppd_[ppd_.game_id.isin(REG)]
dbk_ = ppd_.groupby(['game_id', 'play_id']).dropback_duration.max()      # recorded on the offensive-line rows
wgo_ = ppd_[ppd_.nfl_id.isin(W.index) & (ppd_.route_ran == 'GO')].drop(columns='dropback_duration').join(dbk_, on=['game_id', 'play_id'])
DBK_T = wgo_[wgo_.target == 1].dropback_duration.dropna()
print(f'Snap-to-throw on targeted GO routes of tracked WRs: median {DBK_T.median():.2f} s (n {len(DBK_T)}). Held for that long, '
      f'+{raw_slope * sd_go:.2f} yd/s (1 SD) is {raw_slope * sd_go * DBK_T.median():.2f} yd and +{raw_slope * 0.5:.2f} yd/s '
      f'(a 0.5 yd/s go-route gap) is {raw_slope * 0.5 * DBK_T.median():.2f} yd -- an upper bound, since max speed is not held '
      f'for the whole stem')

# added-variable outliers (large negative game residuals)""")

# ---------------------------------------------------------------- new ball-timing cell after the role cell
ball_md = md("""### Is Go-Route Speed a ball-timing artefact?
The Combine go route is a thrown-ball drill, so peak speed could depend on when the ball is thrown and on whether the WR
throttles down to track it. The cell below:
- locates the peak on each rep (yards and seconds after the first step);
- for the 2025 reps, the only class with **ball tracking** in this drill, finds the release (ball speed above 12 yd/s), the
  ball's arrival (within 1.5 yd of the WR) and whether it was caught (within 0.75 yd for at least 0.5 s);
- rebuilds Go-Route Speed from the **stem only** (max speed in the first 20, 25 or 30 yd of the path, for every class) and
  refits the frozen model with it.""")
ball_code = code("""ctb = pd.read_csv(D + 'combine_tracking.csv', usecols=['draft_year', 'event_id', 'nfl_id', 'entity_type', 'time', 'drill_name',
                                                      'x', 'y', 's'])
ctb = ctb[ctb.drill_name == 'GO_ROUTE_RIGHT'].sort_values(['event_id', 'time'])
brows = []
for ev, d in ctb.groupby('event_id', sort=False):
    p = d[d.entity_type == 'PLAYER']
    if p.empty: continue
    s3 = sm3(p.s.to_numpy(float))
    if s3.max() > 12.5 or (s3 > 0.5).sum() < 11: continue
    mv = np.flatnonzero(s3 > 0.5); a, b = mv[0], mv[-1]
    xs, ys = sm3(p.x.to_numpy(float)), sm3(p.y.to_numpy(float))
    cum = np.zeros(len(s3)); cum[a + 1:] = np.cumsum(np.hypot(np.diff(xs[a:]), np.diff(ys[a:])))
    k = a + int(np.argmax(s3[a:b + 1]))
    r = dict(event_id=ev, nfl_id=int(p.nfl_id.iloc[0]), year=int(p.draft_year.iloc[0]), peak=s3[a:b + 1].max(),
             d_peak=cum[k], t_peak=(k - a) / 10, has_ball=False)
    for N in (20, 25, 30):
        j = np.flatnonzero(cum[a:b + 1] <= N)
        r[f'cap{N}'] = s3[a:a + j[-1] + 1].max() if len(j) and cum[b] >= N else np.nan
    bl = d[d.entity_type == 'BALL']
    if len(bl):
        m = p[['time', 'x', 'y']].merge(bl[['time', 'x', 'y', 's']], on='time', suffixes=('', '_b'), how='left')
        bs = sm3(m.s.to_numpy(float)); dist = np.hypot(m.x - m.x_b, m.y - m.y_b).to_numpy()
        rel = np.flatnonzero(bs > 12)
        if len(rel):
            r0 = rel[0]; arr_ = np.flatnonzero((np.arange(len(dist)) > r0) & (dist < 1.5))
            if len(arr_):
                ar = arr_[0]
                runs = ''.join('1' if v < 0.75 else '0' for v in dist[r0:]).split('0')
                r.update(has_ball=True, d_release=cum[r0], t_release=(r0 - a) / 10, d_arrival=cum[ar], t_arrival=(ar - a) / 10,
                         s_arrival=s3[ar], before_arrival=k <= ar, before_release=k <= r0, caught=max(map(len, runs)) >= 5)
    brows.append(r)
GOB = pd.DataFrame(brows)
bb_ = GOB.loc[GOB.groupby('nfl_id').peak.idxmax()].set_index('nfl_id')
bS_ = bb_[bb_.index.isin(SS.index)]
print(f'Best reps of the {len(bS_)} model WRs: peak reached a median {bS_.d_peak.median():.0f} yd (IQR {bS_.d_peak.quantile(.25):.0f}-'
      f'{bS_.d_peak.quantile(.75):.0f}) and {bS_.t_peak.median():.1f} s after the first step; within the first 25 yd in '
      f'{np.mean(bS_.d_peak <= 25):.0%}')
Bt_ = GOB[GOB.has_ball].copy(); Bt_['caught'] = Bt_.caught.astype(bool)
print(f'Ball-tracked reps (2025): {len(Bt_)}; caught {Bt_.caught.sum()}. Release at a median {Bt_.d_release.median():.1f} yd '
      f'({Bt_.t_release.median():.1f} s), arrival at {Bt_.d_arrival.median():.1f} yd ({Bt_.t_arrival.median():.1f} s).')
print(f'  Peak comes after the release in {np.mean(~Bt_.before_release.astype(bool)):.0%} of reps and before the ball arrives in '
      f'{np.mean(Bt_.before_arrival.astype(bool)):.0%} (median {np.median(Bt_.t_arrival - Bt_.t_peak):.1f} s before); the WR then '
      f'slows a median {np.median(Bt_.peak - Bt_.s_arrival):.2f} yd/s by the catch point.')
print(f'  Peak, caught vs not caught: median {Bt_[Bt_.caught].peak.median():.2f} vs {Bt_[~Bt_.caught].peak.median():.2f} yd/s '
      f'(Mann-Whitney p {stats.mannwhitneyu(Bt_[Bt_.caught].peak, Bt_[~Bt_.caught].peak).pvalue:.2f}); r(peak, release point) '
      f'{Bt_[["peak", "d_release"]].corr().iloc[0, 1]:+.2f}, r(peak, arrival time) {Bt_[["peak", "t_arrival"]].corr().iloc[0, 1]:+.2f}')
SX_ = SS.join(GOB.groupby('nfl_id')[['cap20', 'cap25', 'cap30']].max())
assert np.allclose(bb_.peak.reindex(SS.index), SS.go)
BALLCHK = {}
for N in (20, 25, 30):
    BALLCHK[N] = fl_ctrl(SX_, f'cap{N}', 'g_top', BASE)
    print(f'  Stem only (max speed in the first {N} yd): {fmt2(BALLCHK[N])}; r with Go-Route Speed '
          f'{SX_[["go", f"cap{N}"]].corr().iloc[0, 1]:.2f}  {elapsed()}')""")
i = find('# ROLE AND FOOTBALL-UNIT CHECKS')
cells[i + 1:i + 1] = [ball_md, ball_code]

# ---------------------------------------------------------------- Figure 5: compact forest
i = find('# Figure 5: robustness forest')
s = src(cells[i])
head = s[:s.index('# Figure 5: robustness forest')]
setsrc(i, head + """# Figure 5: robustness forest (compact: key specifications that hold + every specification whose CI includes 0)
F = pd.DataFrame(FOREST)
getf = lambda lab: F[F.label == lab].iloc[0].to_dict()
KEEP = [('Frozen primary (forty + weight)', getf('Primary (forty + weight)')),
        ('+ draft-year fixed effects', getf('+ draft-year fixed effects')),
        ('Go speed rebuilt from x/y', getf('Go speed from x/y displacement')),
        ('+ 40 peak, 10-yd split, height, pick', getf('All four added')),
        ('+ slot share, deep share, aDOT', getf('+ slot + deep + aDOT')),
        ('Outcome: p90 route top speed', getf('p90 route top speed')),
        ('Go speed from the first 30 yd only', dict(BALLCHK[30])),
        ('Go speed from the first 25 yd only', dict(BALLCHK[25])),
        ('Class 2023 only', getf('Class 2023 only')), ('Class 2024 only', getf('Class 2024 only')),
        ('Class 2025 only', getf('Class 2025 only')), ('Without class 2025', getf('Without class 2025')),
        ('Outcome: p90, no-catch routes', getf('p90, no-catch routes')),
        ('Outcome: p90, GO routes only', getf('p90, GO routes only')),
        ('Outcome: outside routes only', getf('Outcome: outside routes only')),
        ('Outcome: slot routes only', getf('Outcome: slot routes only'))]
fig, ax = plt.subplots(figsize=(11, 0.47 * len(KEEP) + 2.9))
fig.subplots_adjust(left=0.36, right=0.84, top=0.86, bottom=0.12)
for k_, (lab, r_) in enumerate(KEEP):
    yk = -k_ - (0.8 if r_['lo'] <= 0 else 0)
    col = BLUE if k_ == 0 else (ORANGE if r_['lo'] <= 0 else DGREY)
    ax.plot([r_['lo'], r_['hi']], [yk, yk], color=col, lw=2.5)
    ax.plot(r_['beta'], yk, 'o', color=col, ms=11 if k_ == 0 else 8)
    ax.text(-0.02, yk, lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=12)
    ax.text(1.02, yk, f"{r_['beta']:+.2f}  n {r_['n']}", transform=ax.get_yaxis_transform(), va='center', fontsize=11,
            color=DGREY)
ax.axvline(0, color='black', lw=1); ax.axvline(prim['beta'], color=BLUE, lw=1, ls=':')
ax.set_xlim(-0.75, 1.4); ax.set_ylim(-len(KEEP) - 0.6, 0.7); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xticks([-0.5, 0, 0.5, 1.0]); ax.set_xlabel('Standardised beta of Go-Route Speed (95% CI, HC3)')
nfail = int((F.lo <= 0).sum())
fig.text(0.01, 0.975, 'Go-Route Speed survives added controls; it is not significant within\\nsingle classes or on narrower outcomes',
         fontsize=16, fontweight='bold', va='top')
fig.text(0.01, 0.885, f'Of the {len(F)} robustness specifications run, {len(F) - nfail} have a CI above 0; all {nfail} that include 0 '
         'are shown (orange)', fontsize=12, color=DGREY, va='top')
foot(fig, 'blue = frozen primary; stem-only rows are the ball-timing check; regular-season games only')
save(fig, 'fig5_robustness_forest.png')""")

# ---------------------------------------------------------------- Figure 2: label the forty
i = find('# Figure 2: the signal map')
rep(i, """        if r_.drill == 'WR:POST_CORNER_ROUTE_RIGHT' and mm == 'peak_acc':""",
    """        if r_.drill == 'FORTY_YARD_DASH:FORTY_YARD_DASH' and mm == 'peak_speed':
            ax.scatter([r_.transfer_r], [yj[k_]], s=r_.n_transfer * 0.6, facecolor='none', edgecolor='black', lw=1.4, zorder=4)
            ax.annotate(f'Forty (tracked peak)\\nr {r_.transfer_r:+.2f}', (r_.transfer_r, yj[k_]), xytext=(-0.05, 0.62),
                        fontsize=11, color=DGREY, ha='right', va='center', arrowprops=dict(arrowstyle='-', color=DGREY, lw=1))
        if r_.drill == 'WR:POST_CORNER_ROUTE_RIGHT' and mm == 'peak_acc':""")

# ---------------------------------------------------------------- specificity: components alone + Figure 3 labels
i = find('# Step 2: the pre-registered tests')
rep(i, """pr_, se2 = SPEC['primary'], SPEC['secondary']""",
    """# post hoc: each component of the score alone (the outcome is top speed, so component (a) is partly circular)
GLT['A_only'] = zc(GLT.a_share); GLT['B_only'] = zc(GLT.b_runup)
for col_, lab_ in (('A_only', '(a) speed share only'), ('B_only', '(b) run-up only')):
    spec_primary(PSR, col=col_, tag=f'post hoc: {lab_}')
    spec_primary(PSR[~PSR.drill.isin(['WR:GO_ROUTE_RIGHT', 'FORTY_YARD_DASH:FORTY_YARD_DASH'])], col=col_,
                 tag=f'post hoc: {lab_}, without go route + forty')
print(f"r(speed share, run-up) across drills = {GLT[['a_share', 'b_runup']].corr().iloc[0, 1]:+.2f}")
pr_, se2 = SPEC['primary'], SPEC['secondary']""")
i = find('# Figure 3: the specificity test')
rep(i, "ax.set_ylabel('Top-speed transfer to games (partial r)')",
    "ax.set_ylabel('Top-speed transfer to games\\n(partial r)')")
rep(i, """ax.set_title(f'The more a drill looks like a game rep, the better its top speed transfers\\n'
             f'pre-registered test passes: slope {pr_["slope"]:+.3f} per SD, permutation p {pr_["p_perm"]:.4f}, '
             f'{pr_["n_drills"]} drills', loc='left')""",
    """ax.set_title(f'Supporting evidence: drills that look more like a game rep transfer more top speed\\n'
             f'slope {pr_["slope"]:+.3f} (Fisher-z of partial r per SD of game-likeness), permutation p {pr_["p_perm"]:.4f}, '
             f'{pr_["n_drills"]} drills', loc='left', fontsize=14)""")
rep(i, """foot(fig, f'top speed only (all-measure test p {se2["p_perm_shared"]:.2f}); without go route + forty p '
          f'{SPEC["post hoc: without the go route and the forty"]["p_perm"]:.3f}\\nbars = 95% bootstrap CI; regular-season games')""",
    """foot(fig, f'top speed only (all-measure test p {se2["p_perm_shared"]:.2f}); without go route + forty p '
          f'{SPEC["post hoc: without the go route and the forty"]["p_perm"]:.3f}; run-up component alone p '
          f'{SPEC["post hoc: (b) run-up only"]["p_perm"]:.4f}\\npre-registered after the signal map; bars = 95% bootstrap CI; '
          'regular-season games')""")

# ---------------------------------------------------------------- Figure 6: align panel titles
i = find('# Figure 6: DB panel')
rep(i, "a1.set_title('A. 2024 BP45 clips are cut short', loc='left')", "a1.set_title('A. 2024 BP45 clips are cut short', loc='left', pad=34)")

# ---------------------------------------------------------------- R75 cell: attenuation note
i = find("print(f'Go route parallel-forms reliability {rel_f:.2f} [{lo_f:.2f}, {hi_f:.2f}]')")
rep(i, "print(f'Go route parallel-forms reliability {rel_f:.2f} [{lo_f:.2f}, {hi_f:.2f}]')",
    """print(f'Go route parallel-forms reliability {rel_f:.2f} [{lo_f:.2f}, {hi_f:.2f}]; mean of 2 reps {2 * rel_f / (1 + rel_f):.2f}, '
      f'of 4 reps {4 * rel_f / (1 + 3 * rel_f):.2f}. With one rep the observed beta is attenuated by about sqrt({rel_f:.2f}) = '
      f'{np.sqrt(rel_f):.2f} if this reliability is right (illustration only; the test-retest estimate from 7 WRs is far higher)')""")

# ---------------------------------------------------------------- section 9 chain
i = find('## 9. Where the chain breaks: from game speed to production')
setsrc(i, """## 9. Where the chain breaks: from game speed to production
The chain has two links, with the frozen model's controls (forty + weight) throughout:
- **Link 1:** Combine Go-Route Speed → game top speed (the frozen model, n 63).
- **Link 2:** game top speed → receiving production per route (yards per route run, targets per route run), for the model WRs
  with at least 50 regular-season routes.

Link 2 is tested three ways:
1. as is;
2. adding **draft slot** (log pick), an opportunity measure fixed *before* the NFL season;
3. adding **routes per game**. Faster receivers may earn routes, so routes per game is partly a mediator and this control may
   over-control; draft slot does not have that problem.

All variables are z-scored; HC3 errors.""")
i = find("CH = W[['go', 'combine_weight']].copy()")
setsrc(i, """CH = W[['go', 'forty', 'combine_weight', 'g_top', 'log_pick']].copy()
CH = CH[CH.index.isin(S.index)]
CH['routes_pg'] = RT.groupby(['nfl_id', 'game_id']).size().groupby('nfl_id').mean()
r2_ = pp[pp.route_ran.notna() & pp.nfl_id.isin(WR_IDS)]
prod = r2_.groupby('nfl_id').agg(routes=('play_id', 'size'), tgt=('target', 'sum'), yds=('rec_yards', 'sum'))
prod = prod[prod.routes >= 50]
CH['yprr'] = prod.yds / prod.routes; CH['tprr'] = prod.tgt / prod.routes


def zols(d, yv, xv, ctrl):
    d = d.dropna(subset=[yv, xv] + ctrl).copy()
    for c in [yv, xv] + ctrl: d[c] = z(d[c])
    m = smf.ols(f'{yv} ~ {xv} + ' + ' + '.join(ctrl), d).fit(cov_type='HC3', use_t=True)
    lo, hi = m.conf_int().loc[xv]
    return dict(n=len(d), beta=m.params[xv], lo=lo, hi=hi, p=m.pvalues[xv])


FW = ['forty', 'combine_weight']
CHR = [dict(link='Link 1', label='Go-Route Speed → game top speed', **zols(CH, 'g_top', 'go', FW))]
for yv, ylab in (('yprr', 'yards/route'), ('tprr', 'targets/route')):
    CHR.append(dict(link='Link 2', label=f'Game top speed → {ylab}', **zols(CH, yv, 'g_top', FW)))
    CHR.append(dict(link='Link 2', label='   ... + draft slot', **zols(CH, yv, 'g_top', FW + ['log_pick'])))
    CHR.append(dict(link='Link 2', label='   ... + routes/game (may over-control)', **zols(CH, yv, 'g_top', FW + ['routes_pg'])))
for yv, ylab in (('yprr', 'yards/route'), ('tprr', 'targets/route')):
    CHR.append(dict(link='Direct', label=f'Go-Route Speed → {ylab}', **zols(CH, yv, 'go', FW)))
CHR = pd.DataFrame(CHR)
assert abs(CHR.beta[0] - prim['beta']) < 1e-9          # link 1 is the frozen model
display(CHR.round(4))
print(f"r(game top speed, routes/game) {CH[['g_top', 'routes_pg']].corr().iloc[0, 1]:+.2f}; "
      f"r(log pick, routes/game) {CH[['log_pick', 'routes_pg']].corr().iloc[0, 1]:+.2f}")

# Figure 7: where the chain breaks
fig, ax = plt.subplots(figsize=(12, 0.55 * len(CHR) + 2.9))
fig.subplots_adjust(left=0.37, right=0.80, top=0.82, bottom=0.15)
for k_, r_ in CHR.iloc[::-1].reset_index(drop=True).iterrows():
    ok1 = r_.lo > 0 or r_.hi < 0
    col = BLUE if (ok1 and r_.link == 'Link 1') else (ORANGE if ok1 else GREY)
    ax.plot([r_.lo, r_.hi], [k_, k_], color=col, lw=2.5)
    ax.plot(r_.beta, k_, 'o', color=col, ms=9, mfc=col if ok1 else 'white', mew=2)
    ax.text(1.03, k_, f'{r_.beta:+.2f}  p ' + ('< .001' if r_.p < .001 else f'{r_.p:.3f}') + f'  n {r_.n}',
            transform=ax.get_yaxis_transform(), va='center', fontsize=11, color=DGREY)
ax.set_yticks(range(len(CHR)), list(CHR.label.iloc[::-1]), fontsize=12)
ax.axvline(0, color='black', lw=1); ax.set_xlim(-0.75, 0.85); ax.set_xticks([-0.5, 0, 0.5])
ax.set_xlabel('Standardised beta (95% CI, HC3); controls: forty + weight (+ listed)')
fig.text(0.01, 0.975, 'Go-Route Speed reaches game speed (blue); game speed reaches yards per route\\n'
         'only until draft slot is controlled', fontsize=16, fontweight='bold', va='top')
foot(fig, 'regular season; frozen-model WRs (n 63), production rows need >= 50 routes; hollow = CI includes 0;\\n'
          'orange = raw link that does not survive an opportunity control')
save(fig, 'fig7_chain.png')""")

# ---------------------------------------------------------------- section 10 PSOE with class fixed effects
i = find('## 10. PSOE leaderboard: Play Speed over Expected')
rep(i, "2. Subtract the speed **expected from his forty and weight** (an OLS fit on WRs with at least 5 such games).",
    "2. Subtract the speed **expected from his forty, weight and draft class** (an OLS fit with class fixed effects on WRs with at\n   least 5 such games). The class term matters: at the same forty and weight, the 2024 class runs slower in games, so\n   without it the board would partly rank classes.")
i = find('MIN_ROUTES, MIN_GAMES_TABLE = 10, 8')
rep(i, """fitset = Q[Q.games >= 5]
mod = sm.OLS(fitset.route_top, sm.add_constant(fitset[BASE])).fit()
Q['expected'] = mod.predict(sm.add_constant(Q[BASE]))""",
    """fitset = Q[Q.games >= 5]
mod0 = sm.OLS(fitset.route_top, sm.add_constant(fitset[BASE])).fit()          # forty + weight only (for comparison)
CLS = lambda d: pd.get_dummies(d.draft_year, prefix='y', drop_first=True, dtype=float)
Xfit = sm.add_constant(fitset[BASE].join(CLS(fitset)))
mod = sm.OLS(fitset.route_top, Xfit).fit()                                     # + draft-class fixed effects
print('Class effects on route top speed at fixed forty + weight (vs 2023): ' +
      ', '.join(f'{k[2:]} {v:+.2f} yd/s (p {mod.pvalues[k]:.2f})' for k, v in mod.params.items() if k.startswith('y_')))
Q['expected'] = mod.predict(sm.add_constant(Q[BASE].join(CLS(Q)), has_constant='add')[Xfit.columns])
Q['psoe_raw_nofe'] = Q.route_top - mod0.predict(sm.add_constant(Q[BASE]))""")
rep(i, """print(f'Expected route top speed = {mod.params.const:.2f} {mod.params.forty:+.2f} x forty {mod.params.combine_weight:+.4f} x weight '
      f'(R2 {mod.rsquared:.2f}); {len(Q)} WRs ranked; within-player game SD {np.sqrt(s2w):.2f} yd/s; '""",
    """tau2_0 = max(Q.loc[Q.games >= 5, 'psoe_raw_nofe'].var() - Q.loc[Q.games >= 5, 'se2'].mean(), 1e-4)
Q['psoe_nofe'] = tau2_0 / (tau2_0 + Q.se2) * Q.psoe_raw_nofe
Lc_ = Q[Q.go.notna() & (Q.games >= MIN_GAMES_TABLE)]
print(f'Spearman(PSOE with class FE, without) over the {len(Lc_)} table WRs = {stats.spearmanr(Lc_.psoe, Lc_.psoe_nofe)[0]:.2f}; '
      f'mean PSOE by class with FE {Lc_.groupby("draft_year").psoe.mean().round(2).to_dict()}, without '
      f'{Lc_.groupby("draft_year").psoe_nofe.mean().round(2).to_dict()}')
print(f'Expected route top speed = {mod.params.const:.2f} {mod.params.forty:+.2f} x forty {mod.params.combine_weight:+.4f} x weight '
      f'+ class effects (R2 {mod.rsquared:.2f}); {len(Q)} WRs ranked; within-player game SD {np.sqrt(s2w):.2f} yd/s; '""")
rep(i, """fig, ax = plt.subplots(figsize=(12.5, 8.4)); ax.axis('off')
fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.10)""",
    """fig, ax = plt.subplots(figsize=(12.5, 7.3)); ax.axis('off')
fig.subplots_adjust(left=0.02, right=0.98, top=0.835, bottom=0.03)""")
rep(i, """fig.text(0.01, 0.975, 'Play Speed over Expected (PSOE): who plays faster than his forty and weight predict', fontsize=16,
         fontweight='bold', va='top')""",
    """fig.text(0.01, 0.975, 'Play Speed over Expected (PSOE): who plays faster than his forty, weight and class predict',
         fontsize=16, fontweight='bold', va='top')""")
rep(i, """f'({len(Q)} WRs have a PSOE). Shrunk toward 0;\\nwhere 80% intervals overlap, the order is not meaningful. '
         f'Low PSOE is a prompt to check injury and role, not a verdict.', fontsize=12, color=DGREY, va='top')""",
    """f'({len(Q)} WRs have a PSOE). Expectation includes draft-class\\nfixed effects; shrunk toward 0; where 80% intervals '
         f'overlap, the order is not meaningful. Low PSOE is a prompt to check role and health, not a verdict.', fontsize=12,
         color=DGREY, va='top')""")
rep(i, """foot(fig, f'regular-season games with >= {MIN_ROUTES} routes; empirical-Bayes shrinkage; PSOE does not predict receiving '
          'production')
save(fig, 'table1_psoe_leaderboard.png')""",
    """fig.canvas.draw()
bb_t = tb.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
fig.text(0.01, bb_t.y0 - 0.025, SRC + f' | regular-season games with >= {MIN_ROUTES} routes; empirical-Bayes shrinkage; PSOE does not '
         'predict receiving production', fontsize=10, color=DGREY, ha='left', va='top')
fig.savefig(FIG + 'table1_psoe_leaderboard.png', dpi=200, bbox_inches='tight', pad_inches=0.12); plt.show()""")

# ---------------------------------------------------------------- section 11 animation
i = find('## 11. Animation: same forty, different go route, different season')
setsrc(i, """## 11. Animation: same forty, different go route, different season
The pair comes from the outcome-blind rule in section 4 (forties within 0.02 s, weights within 10 lb, same draft class,
at least 15 regular-season games each, largest Go-Route Speed gap). It is an illustration; the evidence is the base rate.

- **Top:** each player's fastest Combine go rep on a field, from his first step (x/y tracking).
- **Bottom:** a representative regular-season GO route for each player, from the snap: among his GO routes that last at least
  6 s and keep a clean vertical stem (within 5 yd of the starting lane for 4 s), the one whose top speed is closest to the
  median of all his GO routes. Both panels run on the same clock (10 Hz).
- **Hollow ghost:** the same path at the speed his forty and weight predict: on the Combine rep, the expected Go-Route Speed;
  in the NFL rep, his expected season game speed (path progress scaled by expected / actual).""")
i = find('go_exp_mod = sm.OLS(S.go, sm.add_constant(S[BASE])).fit()\ngm_ = ')
setsrc(i, open('analysis/final/revise/r2_anim_cell.py', encoding='utf-8').read())

# ---------------------------------------------------------------- headline numbers
i = find('HL = [')
rep(i, """    ('Chain: route top -> YPRR, raw | + routes/game', ' | '.join(f"{r_.beta:+.2f} (p {r_.p:.3f})" for _, r_ in CHR.iloc[[2, 3]].iterrows())),
]""", """    ('Chain: game top -> YPRR raw | + draft slot | + routes/game', ' | '.join(f"{r_.beta:+.2f} (p {r_.p:.3f})" for _, r_ in CHR.iloc[[1, 2, 3]].iterrows())),
    ('Equal-forty pairs, class-centred, gap >= 0.5: n, concordance, p',
     f"{PAIRS_CC[('class-centred go + game speed', 0.5)]['n']}, {100 * PAIRS_CC[('class-centred go + game speed', 0.5)]['conc']:.0f}%, "
     f"{PAIRS_CC[('class-centred go + game speed', 0.5)]['p']:.4f}"),
    ('Stem-only go speed (first 30 / 25 yd): beta, p', ' | '.join(f"{BALLCHK[N]['beta']:+.3f}, {BALLCHK[N]['p']:.3f}" for N in (30, 25))),
    ('Specificity, run-up component alone: slope, perm p', f"{SPEC['post hoc: (b) run-up only']['slope']:+.3f}, {SPEC['post hoc: (b) run-up only']['p_perm']:.4f}"),
]""")

# ---------------------------------------------------------------- limitations
i = find('## Limitations, and what this notebook does not claim')
rep(i, """- **Measurement.** Only 7 WRs ran the go route twice.""",
    """- **No out-of-sample validation.** Leave-one-class-out prediction gain is +6.6% with a 95% CI from −18.5% to +29.5%.
- **Ball timing.** The peak comes while the ball is in the air but before it arrives. A stem-only version (first 30 yd)
  keeps the effect; shorter stems, which end before most WRs reach top speed, do not reach significance.
- **Measurement.** Only 7 WRs ran the go route twice.""")
json.dump(nb, open(NB, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('patched', len(cells), 'cells')
