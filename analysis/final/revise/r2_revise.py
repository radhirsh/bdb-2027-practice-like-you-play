"""Revision 2 analyses (judge fixes 1, 2, 4, 6 and the specificity component check). Regular-season games only.

Inputs: r2_cache/state.pkl (the companion notebook's state, built by r2_state_dump.py from the raw CSVs) and
data/nfl-big-data-bowl-2027/player_play.csv (dropback_duration only).
Outputs: r2_revise.txt, r2_pairs_top.csv, r2_psoe_fe.csv, r2_chain.csv, r2_spec_components.json, r2_anim_plays.json
Usage (project root): .venv/Scripts/python.exe analysis/final/revise/r2_revise.py
"""
import pickle, json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

OUT = 'analysis/final/revise/'
st = pickle.load(open(OUT + 'r2_cache/state.pkl', 'rb'))
W, S, SS, G, RT, Q, BASE = st['W'], st['S'], st['SS'], st['G'], st['RT'], st['Q'], st['BASE']
pl, gm = st['pl'], st['gm']
REG = set(gm.loc[gm.season_type == 'REG', 'game_id'])
lines = []


def P(s=''):
    print(s); lines.append(s)


z = lambda v: (v - v.mean()) / v.std(ddof=1)

# ---------------------------------------------------------------------------------------------------------------
P('1. CASE PAIRS: the outcome-blind rule, top 3 pairs (forty within 0.02 s, weight within 10 lb, same class, >= 15 games)')
fo, go, gt = SS.forty.to_numpy(), SS.go.to_numpy(), SS.g_top.to_numpy()
ii, jj = np.triu_indices(len(SS), 1)
mfull = sm.OLS(SS.g_top, sm.add_constant(SS[['go'] + BASE])).fit()
mbase = sm.OLS(SS.g_top, sm.add_constant(SS[BASE])).fit()
pred = mfull.fittedvalues
rows = []
for a, b in zip(ii, jj):
    A, B = SS.iloc[a], SS.iloc[b]
    if (abs(A.forty - B.forty) <= 0.02 + 1e-9 and abs(A.combine_weight - B.combine_weight) <= 10
            and A.draft_year == B.draft_year and min(A.n_games, B.n_games) >= 15):
        f_, s_ = (SS.index[a], SS.index[b]) if A.go >= B.go else (SS.index[b], SS.index[a])
        F, Sl = SS.loc[f_], SS.loc[s_]
        rows.append(dict(fast=F.display_name, slow=Sl.display_name, cls=int(F.draft_year), forty_fast=F.forty,
                         forty_slow=Sl.forty, pick_fast=F.draft_overall_pick, pick_slow=Sl.draft_overall_pick,
                         go_gap=F.go - Sl.go, pred_gap=pred[f_] - pred[s_], obs_gap=F.g_top - Sl.g_top,
                         fast_id=f_, slow_id=s_))
PR = pd.DataFrame(rows).sort_values('go_gap', ascending=False).reset_index(drop=True)
PR['concordant'] = PR.obs_gap > 0
PR.to_csv(OUT + 'r2_pairs_top.csv', index=False)
P(f'  pairs meeting the rule: {len(PR)}; faster go-route runner plays faster in {PR.concordant.sum()} of {len(PR)}')
for k, r in PR.head(3).iterrows():
    P(f'  #{k + 1} {r.fast} vs {r.slow} ({r.cls}; picks {r.pick_fast:.0f} vs {r.pick_slow:.0f}): go gap {r.go_gap:.2f}, '
      f'predicted game gap {r.pred_gap:+.2f}, observed {r.obs_gap:+.2f} yd/s')
top3 = PR.head(3)
P(f'  top 3: observed gap positive in {top3.concordant.sum()} of 3; mean predicted {top3.pred_gap.mean():+.2f}, '
  f'mean observed {top3.obs_gap.mean():+.2f}')
# equal-forty base rate with class-centred go and game speed (is the 80% a draft-class artefact?)
cl = SS.draft_year.to_numpy()
goc = go - pd.Series(go).groupby(cl).transform('mean').to_numpy()
gtc = gt - pd.Series(gt).groupby(cl).transform('mean').to_numpy()
eq = np.abs(fo[ii] - fo[jj]) <= 0.02 + 1e-9
pi_, pj_ = ii[eq], jj[eq]
rng = np.random.default_rng(2027)
for lab, gv, tv, sub in (('class-centred go + game speed', goc, gtc, np.ones(eq.sum(), bool)),
                         ('raw, same-class pairs only', go, gt, cl[pi_] == cl[pj_])):
    a_, b_ = pi_[sub], pj_[sub]
    dt_ = tv[a_] - tv[b_]
    for thr in (0.0, 0.5):
        k = np.abs(gv[a_] - gv[b_]) >= thr
        c = np.mean(np.sign((gv[a_] - gv[b_])[k]) == np.sign(dt_[k]))
        nul = []
        for _ in range(5000):
            g2 = rng.permutation(gv); kk = np.abs(g2[a_] - g2[b_]) >= thr
            nul.append(np.mean(np.sign((g2[a_] - g2[b_])[kk]) == np.sign(dt_[kk])) if kk.any() else np.nan)
        P(f'  equal-forty pairs, {lab}: go gap >= {thr}: {k.sum()} pairs, faster go-route runner plays faster in {c:.0%} '
          f'(shuffle null, one-sided p {(1 + np.nansum(np.array(nul) >= c)) / 5001:.4f})')
av = st['AV']
for pid in st['PAIR']:
    P(f'  added-variable residual {SS.display_name[pid]}: game {av.ry[pid]:+.2f}, go {av.rx[pid]:+.2f} yd/s; pick '
      f'{SS.draft_overall_pick[pid]:.0f}')

# ---------------------------------------------------------------------------------------------------------------
P('\n2. FOOTBALL UNITS: what 0.17 yd/s means on a vertical stem')
ppd = pd.read_csv('data/nfl-big-data-bowl-2027/player_play.csv', low_memory=False,
                  usecols=['game_id', 'play_id', 'nfl_id', 'route_ran', 'target', 'dropback_duration'])
ppd = ppd[ppd.game_id.isin(REG)]
dbk = ppd.groupby(['game_id', 'play_id']).dropback_duration.max()        # recorded on the offensive-line rows
wr_go = ppd[ppd.nfl_id.isin(W.index) & (ppd.route_ran == 'GO')].drop(columns='dropback_duration').join(
    dbk, on=['game_id', 'play_id'])
dd_all = wr_go.drop_duplicates(['game_id', 'play_id']).dropna(subset=['dropback_duration']).dropback_duration
dd_t = wr_go[wr_go.target == 1].dropna(subset=['dropback_duration']).dropback_duration
P(f'  QB dropback duration (snap to throw) on regular-season plays where a Combine-tracked WR ran a GO route: '
  f'median {dd_all.median():.2f} s (n {len(dd_all):,}); on plays where that GO route was targeted: median {dd_t.median():.2f} s '
  f'(n {len(dd_t):,})')
sd_go, slope = st['sd_go'], st['raw_slope']
for lab, gap in (('1 SD of Go-Route Speed', slope * sd_go), ('a 0.5 yd/s Go-Route Speed gap', slope * 0.5)):
    P(f'  {lab}: {gap:+.2f} yd/s of per-game max speed; held for 1 s = {gap:.2f} yd; for the median {dd_t.median():.1f} s '
      f'snap-to-throw on targeted GO routes = {gap * dd_t.median():.2f} yd (illustrative upper bound: max speed is '
      f'not held for the whole stem)')

# ---------------------------------------------------------------------------------------------------------------
P('\n3. ATTENUATION: what one noisy go rep implies')
rel = float(st['R75T'].iloc[2].single_rep_rel)
P(f'  parallel-forms reliability {rel:.2f}; if true, the observed beta is attenuated by sqrt(rel) = {np.sqrt(rel):.2f} '
  f'(disattenuated beta would be ~{st["prim"]["beta"] / np.sqrt(rel):.2f}; NOT a claim, illustration only); averaging 2 reps '
  f'gives reliability {2 * rel / (1 + rel):.2f}, 4 reps {4 * rel / (1 + 3 * rel):.2f}')

# ---------------------------------------------------------------------------------------------------------------
P('\n4. PSOE WITH DRAFT-CLASS FIXED EFFECTS (class-centred expectation)')
Qf = Q.copy()
fitset = Qf[Qf.games >= 5]
m0 = sm.OLS(fitset.route_top, sm.add_constant(fitset[BASE])).fit()
X1 = sm.add_constant(fitset[BASE].join(pd.get_dummies(fitset.draft_year, prefix='y', drop_first=True, dtype=float)))
m1 = sm.OLS(fitset.route_top, X1).fit()
P(f'  class effects on route top speed at fixed forty + weight (vs 2023): '
  + ', '.join(f'{k[2:]} {v:+.2f} yd/s (p {m1.pvalues[k]:.2f})' for k, v in m1.params.items() if k.startswith('y_')))
P(f'  raw route top speed by class (mean, WRs with >= 5 games): {fitset.groupby("draft_year").route_top.mean().round(2).to_dict()}')
Xq = sm.add_constant(Qf[BASE].join(pd.get_dummies(Qf.draft_year, prefix='y', drop_first=True, dtype=float)), has_constant='add')
Qf['expected_fe'] = m1.predict(Xq[X1.columns])
Qf['psoe_raw_fe'] = Qf.route_top - Qf.expected_fe
s2w = st['s2w']
tau2_fe = max(Qf.loc[Qf.games >= 5, 'psoe_raw_fe'].var() - Qf.loc[Qf.games >= 5, 'se2'].mean(), 1e-4)
Qf['shrink_fe'] = tau2_fe / (tau2_fe + Qf.se2)
Qf['psoe_fe'] = Qf.shrink_fe * Qf.psoe_raw_fe
Qf['psoe_fe_sd'] = np.sqrt(tau2_fe * Qf.se2 / (tau2_fe + Qf.se2))
Qf['lo80_fe'], Qf['hi80_fe'] = Qf.psoe_fe - 1.2816 * Qf.psoe_fe_sd, Qf.psoe_fe + 1.2816 * Qf.psoe_fe_sd
L = Qf[Qf.go.notna() & (Qf.games >= 8)].copy()
L['rank_old'] = L.psoe.rank(ascending=False).astype(int); L['rank_fe'] = L.psoe_fe.rank(ascending=False).astype(int)
rho = stats.spearmanr(L.psoe, L.psoe_fe)[0]
P(f'  tau: {np.sqrt(st["tau2"]):.2f} (no FE) -> {np.sqrt(tau2_fe):.2f} yd/s (FE); Spearman(old, FE) over {len(L)} ranked WRs = {rho:.2f}')
P(f'  class mix, old top 10: {L.nsmallest(10, "rank_old").draft_year.value_counts().sort_index().to_dict()}; '
  f'old bottom 5: {L.nlargest(5, "rank_old").draft_year.value_counts().sort_index().to_dict()}')
P(f'  class mix, FE top 10: {L.nsmallest(10, "rank_fe").draft_year.value_counts().sort_index().to_dict()}; '
  f'FE bottom 5: {L.nlargest(5, "rank_fe").draft_year.value_counts().sort_index().to_dict()}')
P(f'  mean shrunk PSOE by class, old: {L.groupby("draft_year").psoe.mean().round(2).to_dict()}; FE: '
  f'{L.groupby("draft_year").psoe_fe.mean().round(2).to_dict()}')
dq = Qf.dropna(subset=['go', 'psoe_fe'])
P(f'  r(Go-Route Speed, FE PSOE) = {dq[["go", "psoe_fe"]].corr().iloc[0, 1]:+.2f} (n {len(dq)}); old r '
  f'{dq[["go", "psoe"]].corr().iloc[0, 1]:+.2f}')
P('  FE leaderboard top 10 / bottom 5:')
show = pd.concat([L.nsmallest(10, 'rank_fe'), L.nlargest(5, 'rank_fe').iloc[::-1]])
for _, r in show.iterrows():
    P(f'    {r.rank_fe:2d} (old {r.rank_old:2d}) {r.display_name:24s} {int(r.draft_year)} PSOE {r.psoe_fe:+.2f} '
      f'[{r.lo80_fe:+.2f}, {r.hi80_fe:+.2f}] go {r.go:.2f} games {int(r.games)}')
for nm in ('Ricky Pearsall', 'Jalen Washington', 'Brian Thomas Jr.', 'Adonai Mitchell'):
    k = L[L.display_name == nm]
    if len(k):
        P(f'  {nm}: old rank {int(k.rank_old.iloc[0])}, FE rank {int(k.rank_fe.iloc[0])} of {len(L)}; FE PSOE '
          f'{k.psoe_fe.iloc[0]:+.2f} [{k.lo80_fe.iloc[0]:+.2f}, {k.hi80_fe.iloc[0]:+.2f}]')
Qf.to_csv(OUT + 'r2_psoe_fe.csv')

# ---------------------------------------------------------------------------------------------------------------
P('\n5. CHAIN WITH THE FROZEN CONTROLS (forty + weight) AND A PRE-PERIOD OPPORTUNITY CONTROL (draft slot)')
CH = st['CH'].join(W[['forty', 'log_pick', 'draft_year']])


def zols(d, yv, xv, ctrl):
    d = d.dropna(subset=[yv, xv] + ctrl).copy()
    for c in [yv, xv] + ctrl: d[c] = z(d[c])
    m = smf.ols(f'{yv} ~ {xv} + ' + ' + '.join(ctrl), d).fit(cov_type='HC3', use_t=True)
    lo, hi = m.conf_int().loc[xv]
    return dict(n=len(d), beta=m.params[xv], lo=lo, hi=hi, p=m.pvalues[xv])


FW = ['forty', 'combine_weight']
GT_ROWS = []
# common sample: WRs with go, forty, weight, route top speed, >= 50 routes (yprr present)
CH = CH.join(W[['g_top']])
CC = CH.dropna(subset=['go', 'forty', 'combine_weight', 'm_route_top', 'yprr'])
C63 = CH[CH.index.isin(S.index)]
P('  (a) with the frozen outcome g_top as the game-speed link, frozen sample (n 63) and its WRs with >= 50 routes:')
for lab, (yv, xv, ctrl) in {'Link 1  Go-Route Speed → g_top (frozen)': ('g_top', 'go', FW),
                            'Link 2  g_top → yards/route': ('yprr', 'g_top', FW),
                            '        ... + draft slot': ('yprr', 'g_top', FW + ['log_pick']),
                            '        ... + routes/game': ('yprr', 'g_top', FW + ['routes_pg']),
                            'Link 2  g_top → targets/route': ('tprr', 'g_top', FW),
                            '        ... + draft slot ': ('tprr', 'g_top', FW + ['log_pick']),
                            '        ... + routes/game ': ('tprr', 'g_top', FW + ['routes_pg']),
                            'Direct  Go-Route Speed → yards/route': ('yprr', 'go', FW),
                            'Direct  Go-Route Speed → targets/route': ('tprr', 'go', FW)}.items():
    o = zols(C63, yv, xv, ctrl)
    P(f'    {lab:44s} beta {o["beta"]:+.3f} [{o["lo"]:+.3f}, {o["hi"]:+.3f}] p {o["p"]:.4f} n {o["n"]}')
    GT_ROWS.append(dict(label=lab.strip(), **o))
P('  (b) route-based speed (the original chain variable) on the common sample:')
P(f'  common sample (go, forty, weight, >= 5 route games, >= 50 routes): n {len(CC)}')
CR = []
CR.append(dict(link='Link 1', label='Go-Route Speed → route top speed', **zols(CC, 'm_route_top', 'go', FW)))
CR.append(dict(link='Link 1', label='Go-Route Speed → p90 route top speed', **zols(CC, 's_route_p90', 'go', FW)))
for yv, ylab in (('yprr', 'yards/route'), ('tprr', 'targets/route')):
    CR.append(dict(link='Link 2', label=f'Route top speed → {ylab}', **zols(CC, yv, 'm_route_top', FW)))
    CR.append(dict(link='Link 2', label='  ... + draft slot (pre-NFL opportunity)', **zols(CC, yv, 'm_route_top', FW + ['log_pick'])))
    CR.append(dict(link='Link 2', label='  ... + routes/game (may over-control)', **zols(CC, yv, 'm_route_top', FW + ['routes_pg'])))
    CR.append(dict(link='Link 2', label=f'p90 route top speed → {ylab}', **zols(CC, yv, 's_route_p90', FW)))
    CR.append(dict(link='Direct', label=f'Go-Route Speed → {ylab}', **zols(CC, yv, 'go', FW)))
CR = pd.DataFrame(CR)
CR.to_csv(OUT + 'r2_chain.csv', index=False)
pd.DataFrame(GT_ROWS).to_csv(OUT + 'r2_chain_gtop.csv', index=False)
for _, r in CR.iterrows():
    P(f'  {r.label:48s} beta {r.beta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] p {r.p:.4f} n {r.n}')
P(f'  r(route top speed, routes/game) = {CC[["m_route_top", "routes_pg"]].corr().iloc[0, 1]:+.2f}; '
  f'r(log pick, routes/game) = {CC[["log_pick", "routes_pg"]].corr().iloc[0, 1]:+.2f}')

# ---------------------------------------------------------------------------------------------------------------
P('\n6. SPECIFICITY: each game-likeness component alone (post hoc; the pre-registered score averages both)')
GLT, PSR = st['GLT'], st['PSR']
zc = lambda v: (v - v.mean()) / v.std()
GLT = GLT.copy(); GLT['A_only'] = zc(GLT.a_share); GLT['B_only'] = zc(GLT.b_runup)
SPC = {}
for col, lab in (('GL', 'pre-registered score (a + b)'), ('A_only', '(a) speed share of own 40 peak only'),
                 ('B_only', '(b) straight-line run-up only')):
    for drop, dl in (([], 'all 43 drills'), (['WR:GO_ROUTE_RIGHT', 'FORTY_YARD_DASH:FORTY_YARD_DASH'], 'without go route + forty')):
        d = PSR[~PSR.drill.isin(drop)].copy(); d['gl'] = d.drill.map(GLT[col]).to_numpy()
        d = d.dropna(subset=['gl'])
        w = d.w.to_numpy(); f = sm.WLS(d.z.to_numpy(), sm.add_constant(d.gl.to_numpy()), weights=w).fit()
        rng = np.random.default_rng(2027); gl = d.gl.to_numpy(); bp = np.empty(10_000)
        for i in range(10_000):
            bp[i] = np.linalg.lstsq(sm.add_constant(rng.permutation(gl)) * np.sqrt(w)[:, None], d.z.to_numpy() * np.sqrt(w),
                                    rcond=None)[0][1]
        pp_ = (1 + (np.abs(bp) >= abs(f.params[1])).sum()) / 10_001
        ci = f.conf_int()[1]
        SPC[f'{col} | {dl}'] = dict(n=len(d), slope=f.params[1], lo=ci[0], hi=ci[1], p_perm=pp_)
        P(f'  {lab:40s} {dl:26s} n {len(d)}  slope {f.params[1]:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  perm p {pp_:.4f}')
P(f'  r(a, b) across drills = {GLT[["a_share", "b_runup"]].corr().iloc[0, 1]:+.2f}')
json.dump(SPC, open(OUT + 'r2_spec_components.json', 'w'), indent=1)

# ---------------------------------------------------------------------------------------------------------------
P('\n7. ANIMATION: representative regular-season GO route for each case-pair WR')
AN = {}
for pid in st['PAIR']:
    g = RT[(RT.nfl_id == pid) & (RT.route_ran == 'GO')].dropna(subset=['top'])
    med = g.top.median()
    k = (g.top - med).abs().idxmin()
    r = g.loc[k]
    AN[int(pid)] = dict(name=SS.display_name[pid], game_id=int(r.game_id), play_id=int(r.play_id), top=float(r.top),
                        median_go_top=float(med), n_go=int(len(g)))
    P(f'  {SS.display_name[pid]}: {len(g)} REG GO routes, median top {med:.2f}; chosen play {int(r.game_id)}/{int(r.play_id)} '
      f'top {r.top:.2f}')
json.dump(AN, open(OUT + 'r2_anim_plays.json', 'w'), indent=1)
open(OUT + 'r2_revise.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
