"""Movement chain: Combine matched measure -> in-game movement trait -> production, per position group.
Pre-specification: analysis/final/chain/prespec.txt. Run from project root:
  .venv\\Scripts\\python.exe analysis\\final\\chain\\chain.py
Outputs (analysis/final/chain/): chain_players.parquet, link1.csv, link2.csv, mediation.csv, chain.log
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/final/chain/'
rng = np.random.default_rng(2027)
NB = 2000

# ---------------------------------------------------------------- players, career, pick
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id')
cr = pd.read_csv(D + 'combine_results.csv').drop_duplicates('nfl_id').set_index('nfl_id')
cs = pd.read_csv(D + 'player_career_successes.csv').set_index('nfl_id')
P = pl.join(cr[['combine_weight', 'forty', 'ten_yd_split']]).join(cs)
P['pick'] = P.draft_overall_pick.fillna(262)
P['log_pick'] = np.log(P.pick)
P['seasons'] = 2026 - P.draft_year
off = P.nfl_position.isin(['WR', 'TE', 'T', 'G', 'C', 'OT', 'OG', 'OL'])
P['unit_snaps'] = np.where(off, P.career_offensive_snaps, P.career_defensive_snaps)
P['gs_ps'] = P.career_games_started / P.seasons
P['snap_share'] = P.unit_snaps / (P.seasons * 17 * 63)
P['forty_spd'] = -P.forty
P['ten_spd'] = -P.ten_yd_split

ca = pd.read_parquet('analysis/agents/audit/combine_attempts.parquet')
P['c40_top'] = ca[ca.drill == 'FORTY_YARD_DASH:FORTY_YARD_DASH'].groupby('nfl_id').peak_speed.mean()
P['pr_v05'] = ca[ca.drill == 'DL:PASS_RUSH_DRILL'].groupby('nfl_id').v05.mean()

# ---------------------------------------------------------------- game plays (REG only)
gm = pd.read_csv(D + 'games.csv')
reg = set(gm.loc[gm.season_type == 'REG', 'game_id'])
pp = pd.read_csv(D + 'player_play.csv', usecols=[
    'game_id', 'play_id', 'nfl_id', 'lined_up_position', 'route_ran', 'target', 'rec_yards', 'player_get_off',
    'coverage_assignment', 'peak_pressure_probability_allowed', 'tackle', 'assist', 'pass_result', 'play_nullified_by_penalty'])
pp = pp[pp.game_id.isin(reg)]
G = pd.read_parquet('analysis/agents/audit/game_player_play.parquet', columns=['game_id', 'play_id', 'nfl_id', 'top', 'v10'])
G = G[G.game_id.isin(reg)].merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='inner')


def mean_min(d, col, k=50):
    g = d.groupby('nfl_id')[col]
    s = g.mean(); s[g.count() < k] = np.nan
    return s


rt = G[G.route_ran.notna()]
P['m_v10_route'] = mean_min(rt, 'v10')
gmax = rt.groupby(['nfl_id', 'game_id']).top.max().groupby('nfl_id')
P['m_route_top'] = gmax.mean().where(gmax.count() >= 5)
# sensitivity (not pre-specified): opportunity-neutral route speed + routes per game
P['s_route_p90'] = rt.groupby('nfl_id').top.quantile(.9).where(rt.groupby('nfl_id').size() >= 50)
P['routes_pg'] = rt.groupby(['nfl_id', 'game_id']).size().groupby('nfl_id').mean()
P['m_route_med'] = rt.groupby('nfl_id').top.median().where(rt.groupby('nfl_id').size() >= 50)
P['m_v10_rush'] = mean_min(G[G.player_get_off.notna()], 'v10')
P['m_v10_cov'] = mean_min(G[G.coverage_assignment.notna()], 'v10')
P['m_v10_pp'] = mean_min(G[G.peak_pressure_probability_allowed.notna()], 'v10')

# ---------------------------------------------------------------- production
r2 = pp[pp.route_ran.notna()]
wr = r2.groupby('nfl_id').agg(routes=('play_id', 'size'), tgt=('target', 'sum'), yds=('rec_yards', 'sum'))
wr = wr[wr.routes >= 50]
P['tprr'] = wr.tgt / wr.routes
P['yprr'] = wr.yds / wr.routes
pf = pd.read_parquet('data/players_features.parquet')
P['soe'] = pf.soe.where(pf.routes >= 50)

rb = pd.read_parquet('analysis/agents/debate/B/rushers_B.parquet')
rush_ok = rb.rushes >= 50
P['pressure_oe'] = rb.pressure_oe.where(rush_ok)
gsign = np.sign(np.corrcoef(*rb[['getoff', 'g_v05_go']].dropna().to_numpy().T)[0, 1])
P['m_getoff'] = (-rb.getoff).where(rush_ok)        # player_get_off is a time: lower = quicker -> negate
P.loc[P.m_v10_rush.isna(), 'm_getoff'] = np.nan
P['grp_rush'] = rb.grp
P['s_v10_go'] = rb.g_v10_go.where(rush_ok)

db = pd.read_parquet('analysis/agents/db/db_players.parquet')
P['c45_bp_speed'] = db.c45_bp_speed
P['m_bp_speed'] = db.b_speed_adj.where(db.n_bp >= 30)
P['db_pos'] = np.where(db.safety.reindex(P.index).fillna(0).astype(bool), 'S', 'CB')
dp = pp[pp.nfl_id.isin(db.index) & pp.lined_up_position.notna()].copy()
dp['tk'] = (dp.tackle.fillna(0).astype(bool) | dp.assist.fillna(0).astype(bool)).astype(float)
dp['ispass'] = dp.pass_result.notna().astype(int)
dp['tk_oe'] = dp.tk - dp.groupby(['lined_up_position', 'ispass']).tk.transform('mean')
t = dp.groupby('nfl_id').tk_oe.agg(['mean', 'size'])
P['tackle_oe'] = t['mean'].where(t['size'] >= 100)

ol = pd.read_parquet('data/oline.parquet')
P['pa_oe'] = ol.pa_oe.where(ol.pass_pro >= 100)

wrp = pd.read_parquet('analysis/agents/debate/D/wr_players.parquet')
P['go'] = wrp.go
P['gauntlet'] = wrp.s3_GAUNTLET_DRILL

# position groups
P['grp'] = None
P.loc[P.index.isin(pf.index), 'grp'] = 'WRTE'
P.loc[P.index.isin(rb.index), 'grp'] = 'RUSH'
P.loc[P.index.isin(db.index), 'grp'] = 'DB'
P.loc[P.index.isin(ol.index), 'grp'] = 'OL'
P['pos'] = P.nfl_position
P.loc[P.grp == 'RUSH', 'pos'] = P.grp_rush
P.loc[P.grp == 'DB', 'pos'] = P.db_pos
P = P[P.grp.notna()].copy()
P.to_parquet(OUT + 'chain_players.parquet')

# ---------------------------------------------------------------- chain spec
CAREER = ['gs_ps', 'snap_share']
GROUPS = {
    'WRTE': dict(sub=P.grp == 'WRTE', Y=['soe', 'yprr', 'tprr'] + CAREER,
                 chains=[('forty_spd', 'm_v10_route'), ('ten_spd', 'm_v10_route'), ('c40_top', 'm_v10_route')]),
    'WR': dict(sub=(P.grp == 'WRTE') & (P.nfl_position == 'WR'), Y=['soe', 'yprr', 'tprr'] + CAREER,
               chains=[('go', 'm_route_top'), ('gauntlet', 'm_route_med')]),
    'RUSH': dict(sub=P.grp == 'RUSH', Y=['pressure_oe'] + CAREER,
                 chains=[('forty_spd', 'm_v10_rush'), ('ten_spd', 'm_v10_rush'), ('c40_top', 'm_v10_rush'), ('pr_v05', 'm_getoff')]),
    'DB': dict(sub=P.grp == 'DB', Y=['tackle_oe'] + CAREER,
               chains=[('forty_spd', 'm_v10_cov'), ('ten_spd', 'm_v10_cov'), ('c40_top', 'm_v10_cov'), ('c45_bp_speed', 'm_bp_speed')]),
    'OL': dict(sub=P.grp == 'OL', Y=['pa_oe'] + CAREER,
               chains=[('forty_spd', 'm_v10_pp'), ('ten_spd', 'm_v10_pp'), ('c40_top', 'm_v10_pp')]),
}


def prep(d, cols):
    d = d.dropna(subset=cols).copy()
    for c in cols:
        if c != 'pos':
            d[c] = (d[c] - d[c].mean()) / d[c].std()
    return d


def rhs(d, extra=''):
    return ('C(pos) + ' if d.pos.nunique() > 1 else '') + 'combine_weight' + extra


def fit(f, d, x):
    m = smf.ols(f, d).fit(cov_type='HC3')
    ci = m.conf_int().loc[x]
    return m.params[x], ci[0], ci[1], m.pvalues[x]


def coef(f, d, x):
    return smf.ols(f, d).fit().params[x]


L1, L2, MED = [], [], []
for g, s in GROUPS.items():
    S = P[s['sub']]
    # link 1
    for X, M in s['chains']:
        d = prep(S, [X, M, 'combine_weight', 'pos'])
        b, lo, hi, p = fit(f'{M} ~ {X} + {rhs(d)}', d, X)
        L1.append(dict(group=g, X=X, M=M, b=b, lo=lo, hi=hi, p=p, n=len(d)))
    # link 2 (family): every distinct mediator x outcome
    for M in dict.fromkeys(m for _, m in s['chains']):
        for Y in s['Y']:
            if (g, M, Y) in {(r['group'], r['M'], r['Y']) for r in L2}: continue
            car = Y in CAREER
            cols = [M, Y, 'combine_weight', 'pos'] + (['log_pick'] if car else [])
            d = prep(S, cols)
            b, lo, hi, p = fit(f'{Y} ~ {M} + {rhs(d, " + log_pick" if car else "")}', d, M)
            L2.append(dict(group=g, M=M, Y=Y, b=b, lo=lo, hi=hi, p=p, n=len(d)))
    # mediation
    for X, M in s['chains']:
        for Y in s['Y']:
            car = Y in CAREER
            ex = ' + log_pick' if car else ''
            cols = [X, M, Y, 'combine_weight', 'pos'] + (['log_pick'] if car else [])
            d = prep(S, cols)
            import patsy
            C_ = np.asarray(patsy.dmatrix(rhs(d, ex), d))
            xv, mv, yv = d[X].to_numpy(), d[M].to_numpy(), d[Y].to_numpy()

            def est(i):
                Ci = C_[i]
                a_ = np.linalg.lstsq(np.c_[xv[i], Ci], mv[i], rcond=None)[0][0]
                b_ = np.linalg.lstsq(np.c_[mv[i], xv[i], Ci], yv[i], rcond=None)[0][0]
                c_ = np.linalg.lstsq(np.c_[xv[i], Ci], yv[i], rcond=None)[0][0]
                return a_, b_, c_
            a, bb, c = est(np.arange(len(d)))
            bs = np.array([est(rng.integers(0, len(d), len(d))) for _ in range(NB)])
            bs = np.c_[bs[:, 0] * bs[:, 1], bs[:, 2], bs[:, 1]]
            q = lambda v: np.nanpercentile(v, [2.5, 97.5])
            (ilo, ihi), (clo, chi), (blo, bhi) = q(bs[:, 0]), q(bs[:, 1]), q(bs[:, 2])
            MED.append(dict(group=g, X=X, M=M, Y=Y, n=len(d), a=a, b_adjX=bb, b_lo=blo, b_hi=bhi, indirect=a * bb,
                            ind_lo=ilo, ind_hi=ihi, total=c, tot_lo=clo, tot_hi=chi))
    print('done', g, flush=True)

L1, L2, MED = pd.DataFrame(L1), pd.DataFrame(L2), pd.DataFrame(MED)
L2['p_holm'] = multipletests(L2.p, method='holm')[1]
L1['ok'] = (L1.lo > 0) | (L1.hi < 0)
L2['ok'] = (L2.lo > 0) | (L2.hi < 0)
MED = MED.merge(L1[['group', 'X', 'M', 'ok']].rename(columns={'ok': 'link1_ok'}), on=['group', 'X', 'M']) \
         .merge(L2[['group', 'M', 'Y', 'ok', 'p_holm']].rename(columns={'ok': 'link2_ok', 'p_holm': 'link2_p_holm'}), on=['group', 'M', 'Y'])
MED['complete'] = MED.link1_ok & MED.link2_ok
MED['complete_holm'] = MED.link1_ok & MED.link2_ok & (MED.link2_p_holm < 0.05)
L1.to_csv(OUT + 'link1.csv', index=False); L2.to_csv(OUT + 'link2.csv', index=False); MED.to_csv(OUT + 'mediation.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
with open(OUT + 'chain.log', 'w') as f:
    f.write(f'get-off sign check: corr(player_get_off, in-game v05) sign = {gsign:+.0f} (negative -> get-off is a time; negated)\n\n')
    for name, T in [('LINK 1  Combine X -> in-game trait M (SD/SD)', L1), ('LINK 2  M -> production (SD/SD; Holm over %d tests)' % len(L2), L2),
                    ('MEDIATION  a*b, bootstrap %d' % NB, MED)]:
        f.write(f'=== {name} ===\n{T.round(3).to_string(index=False)}\n\n')

# ---------------------------------------------------------------- sensitivity (NOT pre-specified; exploratory)
SEN = []
def sens(label, g, X, M, Y, extra_ctrl=()):
    S = P[GROUPS[g]['sub']]
    car = Y in CAREER
    ctrl = list(extra_ctrl) + (['log_pick'] if car else [])
    ex = ''.join(' + ' + c for c in ctrl)
    if X:
        d = prep(S, [X, M, 'combine_weight', 'pos'] + list(extra_ctrl))
        a = fit(f'{M} ~ {X} + {rhs(d, "".join(" + " + c for c in extra_ctrl))}', d, X)
    else:
        a = (np.nan,) * 4
    d = prep(S, [M, Y, 'combine_weight', 'pos'] + ctrl)
    b = fit(f'{Y} ~ {M} + {rhs(d, ex)}', d, M)
    SEN.append(dict(label=label, group=g, X=X, M=M, Y=Y, a=a[0], a_lo=a[1], a_hi=a[2], b=b[0], b_lo=b[1], b_hi=b[2], b_p=b[3], n=len(d)))
for Y in ['yprr', 'tprr', 'soe', 'gs_ps', 'snap_share']:
    sens('route top | routes per game', 'WR', 'go', 'm_route_top', Y, ['routes_pg'])
    sens('route p90 per-route top (opportunity-neutral)', 'WR', 'go', 's_route_p90', Y)
for Y in ['pressure_oe', 'gs_ps', 'snap_share']:
    sens('rusher v10 on GO reps (debate B def.)', 'RUSH', 'forty_spd', 's_v10_go', Y)
    sens('rusher v10 on GO reps + forty ctrl', 'RUSH', None, 's_v10_go', Y, ['forty_spd'])
SEN = pd.DataFrame(SEN); SEN.to_csv(OUT + 'sensitivity.csv', index=False)
with open(OUT + 'chain.log', 'a') as f:
    f.write('=== SENSITIVITY (exploratory, not pre-specified, not in Holm family) ===\n' + SEN.round(3).to_string(index=False) + '\n')
print(open(OUT + 'chain.log').read())
