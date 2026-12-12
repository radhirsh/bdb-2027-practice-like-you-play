"""GATE checks 1 (regular season) + 3 (2024 BP45 truncation) for the DB results.

The DB game pipeline (analysis/agents/db/game_db.py -> game_db_plays.parquet) streams ALL games (PRE + REG + POST);
neither db_transfer.py (b_speed_adj, used by chain link1) nor final/primary/primary.py (DRIVE+) filters season_type.
This script rebuilds both game measures from game_db_plays.parquet with exactly the original context models, on
(a) all games (reproduction) and (b) REG only, and re-runs:
  LINK1  : z(m_bp_speed) ~ z(c45_bp_speed) + C(pos) + z(weight), DBs, HC3 (chain.py spec; n_bp >= 30)
  PRIMARY: z(DRIVE+) ~ z(Combine Drive) + safety + z(weight), HC3 + 10k permutation (primary.py spec; n_bp >= 30)
each also (c) excluding 2024 BP45 reps (z re-standardised without them; 2024 players keep BP90 for Combine Drive,
have no BP45 score for link1) and (d) dropping the 2024 draft class entirely.
Also: BP45 two-rep ICC / R75 (primary.py measurement spec) with and without 2024.
Output: analysis/final/gate/g1_db_results.csv, g1_db.txt
"""
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
D = 'data/nfl-big-data-bowl-2027/'; OUT = 'analysis/final/gate/'
rng = np.random.default_rng(2027)
log = open(OUT + 'g1_db.txt', 'w')
def say(*a):
    s = ' '.join(map(str, a)); print(s, flush=True); log.write(s + '\n'); log.flush()
def z(v): return (v - v.mean()) / v.std()

gm = pd.read_csv(D + 'games.csv'); REG = set(gm.loc[gm.season_type == 'REG', 'game_id'])
pl = pd.read_csv(D + 'players.csv').set_index('nfl_id'); cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')
pp = pd.read_csv(D + 'player_play.csv', usecols=['game_id', 'play_id', 'nfl_id', 'coverage_assignment', 'team_coverage_man_zone'], low_memory=False)
G0 = pd.read_parquet('analysis/agents/db/game_db_plays.parquet').merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')
G0['cov'] = G0.coverage_assignment.fillna('NA'); G0['mz'] = G0.team_coverage_man_zone.fillna('NA')
G0['reg'] = G0.game_id.isin(REG)
st = gm.set_index('game_id').season_type
say('DB game plays by season_type:', G0.game_id.map(st).value_counts().to_dict())
say('  with a backpedal transition (b_speed notna):', G0[G0.b_speed.notna()].game_id.map(st).value_counts().to_dict())

def game_measures(G):
    """b_speed_adj player mean (db_transfer.py spec) and DRIVE+ doe05 (primary.py spec)."""
    d = G.dropna(subset=['b_speed']).copy()
    d['b_speed_adj'] = smf.ols('b_speed ~ C(cov) + C(mz) + b_before_pf', d).fit().resid
    bsp = d.groupby('nfl_id').agg(b_speed_adj=('b_speed_adj', 'mean'), n_bp=('b_speed', 'size'))
    e = G.dropna(subset=['b_v05', 'b_speed', 'b_turn']).copy()
    ctx = smf.ols('b_v05 ~ C(cov) + C(mz) + b_before_pf + bs(b_speed, df=4) + bs(b_turn, df=4) + bs(b_len, df=3) + C(season)', e).fit()
    e['doe05'] = ctx.resid
    dp = e.groupby('nfl_id').agg(doe05=('doe05', 'mean'), n_bp5=('doe05', 'size'))
    return bsp.join(dp, how='outer'), e

# Combine attempts, with draft year by event
A0 = pd.read_parquet('analysis/agents/db/combine_bp_attempts.parquet')
ev = pd.read_csv(D + 'combine_tracking.csv', usecols=['event_id', 'draft_year']).drop_duplicates('event_id').set_index('event_id').draft_year
A0['year'] = A0.event_id.map(ev)
ct = pd.read_csv(D + 'combine_tracking.csv', usecols=['event_id', 'drill_name', 'time', 'draft_year'])
ct = ct[ct.drill_name.str.startswith('BACK_PEDAL')]
ct['time'] = pd.to_datetime(ct.time)
dur = ct.groupby(['event_id', 'drill_name', 'draft_year']).time.agg(lambda t: (t.max() - t.min()).total_seconds()).reset_index()
say('\nClip duration (s) median by drill x year:\n' + dur.groupby(['drill_name', 'draft_year']).time.median().unstack().round(2).to_string())
say('Measured BP attempts by drill x year:\n' + A0.groupby(['drill', 'year']).size().unstack().to_string())
say('BP45 raw bp_speed / v05 / t_bp median by year:\n' + A0[A0.drill == 'bp45'].groupby('year')[['bp_speed', 'v05', 't_bp']].median().round(2).to_string())

def combine_scores(A):
    A = A.copy()
    A['bp_z'] = A.groupby(['drill', 'side']).bp_speed.transform(z)
    A['v05_z'] = A.groupby(['drill', 'side']).v05.transform(z)
    c45 = A[A.drill == 'bp45'].groupby('nfl_id')[['bp_z', 'v05_z']].mean()
    c90 = A[A.drill == 'bp90'].groupby('nfl_id').v05_z.mean()
    C = pd.DataFrame({'c45_bp_speed': c45.bp_z, 'c45_v05': c45.v05_z, 'c90_v05': c90})
    C['c_v05'] = C[['c45_v05', 'c90_v05']].mean(axis=1)
    return C

def table(C, GP):
    X = C.join(GP, how='inner').join(pl[['nfl_position', 'draft_year']]).join(cr[['combine_weight']])
    X = X[X.nfl_position.isin(['CB', 'SS', 'FS', 'DB'])].copy()
    X['safety'] = (X.nfl_position != 'CB').astype(float)
    X['pos'] = np.where(X.safety == 1, 'S', 'CB')
    return X

def link1(X):
    d = X[X.n_bp >= 30].dropna(subset=['c45_bp_speed', 'b_speed_adj', 'combine_weight']).copy()
    for c in ['c45_bp_speed', 'b_speed_adj', 'combine_weight']: d[c] = z(d[c])
    m = smf.ols('b_speed_adj ~ c45_bp_speed + C(pos) + combine_weight', d).fit(cov_type='HC3')
    lo, hi = m.conf_int().loc['c45_bp_speed']
    return dict(n=len(d), beta=m.params.c45_bp_speed, lo=lo, hi=hi, p=m.pvalues.c45_bp_speed, p_perm=np.nan)

def primary(X, nperm=10_000):
    d = X[X.n_bp5 >= 30].dropna(subset=['c_v05', 'doe05', 'combine_weight'])
    Z = sm.add_constant(pd.DataFrame({'cz': z(d.c_v05), 'safety': d.safety, 'combine_weight': z(d.combine_weight)}))
    y = z(d.doe05)
    f = sm.OLS(y, Z).fit(cov_type='HC3'); lo, hi = f.conf_int().loc['cz']
    Xd = Z.to_numpy().copy(); cz = Xd[:, 1].copy(); yy = y.to_numpy(); bp = np.empty(nperm)
    for i in range(nperm):
        Xd[:, 1] = rng.permutation(cz); bp[i] = np.linalg.lstsq(Xd, yy, rcond=None)[0][1]
    return dict(n=len(d), beta=f.params.cz, lo=lo, hi=hi, p=f.pvalues.cz, p_perm=(1 + (np.abs(bp) >= abs(f.params.cz)).sum()) / (nperm + 1))

def icc(W):
    Y = np.asarray(W, float); n, k = Y.shape; g = Y.mean()
    msr = k * ((Y.mean(1) - g) ** 2).sum() / (n - 1); msc = n * ((Y.mean(0) - g) ** 2).sum() / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + g) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse), (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
def k_for(r, t=.75): return np.inf if r <= 0 else t * (1 - r) / (r * (1 - t))
def r75(A, col='v05', nb=2000):
    A = A.copy(); A['vz'] = A.groupby(['drill', 'side'])[col].transform(z)
    W = A[A.drill == 'bp45'].pivot_table(index='nfl_id', columns='side', values='vz').dropna().to_numpy()
    est = icc(W)[1]; bs = np.array([icc(W[rng.integers(0, len(W), len(W))])[1] for _ in range(nb)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(n=len(W), icc_a=est, icc_lo=lo, icc_hi=hi, R75=k_for(est), R75_lo=k_for(hi), R75_hi=k_for(lo))

GP_all, _ = game_measures(G0)
GP_reg, Ereg = game_measures(G0[G0.reg])
A_no24 = A0[~((A0.drill == 'bp45') & (A0.year == 2024))]
C_all, C_no24 = combine_scores(A0), combine_scores(A_no24)
R = []
for gl, GP in [('all games (original)', GP_all), ('REG only', GP_reg)]:
    for cl, CS, drop24 in [('all BP reps', C_all, False), ('excl. 2024 BP45 reps', C_no24, False), ('drop 2024 class', C_all, True)]:
        X = table(CS, GP)
        if drop24: X = X[X.draft_year != 2024]
        R.append(dict(test='LINK1 BP45 backpedal speed -> game backpedal speed', games=gl, combine=cl, **link1(X)))
        R.append(dict(test='PRIMARY Combine Drive -> DRIVE+', games=gl, combine=cl, **primary(X)))
        if gl == 'REG only' and cl == 'all BP reps':
            for yr in (2023, 2024, 2025):
                R.append(dict(test='LINK1 BP45 backpedal speed -> game backpedal speed', games=gl, combine=f'class {yr} only', **link1(X[X.draft_year == yr])))
R = pd.DataFrame(R)
pd.set_option('display.width', 250)
say('\n' + R.round(4).to_string(index=False))
R.to_csv(OUT + 'g1_db_results.csv', index=False)
say('\nREG-only analytic transitions (primary, n_bp>=30 players):', int(Ereg[Ereg.nfl_id.isin(GP_reg.index[GP_reg.n_bp5 >= 30])].shape[0]))
say('\nBP45 two-rep (one per break side) reliability of v0.5 z (ICC(2,1) absolute) and R75:')
for lab, A in [('all classes', A0), ('excl. 2024 BP45', A_no24)]:
    say(f'  {lab}: ', {k: round(v, 3) for k, v in r75(A).items()})
say('BP45 backpedal-speed reliability (bp_speed z):')
for lab, A in [('all classes', A0), ('excl. 2024 BP45', A_no24)]:
    say(f'  {lab}: ', {k: round(v, 3) for k, v in r75(A, 'bp_speed').items()})
# DRIVE+ split-half reliability REG only
e = Ereg[Ereg.nfl_id.isin(GP_reg.index[GP_reg.n_bp5 >= 30])]
rs = []
for _ in range(20):
    a, b = [], []
    for _, g in e.groupby('nfl_id'):
        v = g.doe05.to_numpy(); i = rng.permutation(len(v)); h = len(v) // 2; a.append(v[i[:h]].mean()); b.append(v[i[h:]].mean())
    rs.append(np.corrcoef(a, b)[0, 1])
r = np.mean(rs); say(f'DRIVE+ split-half (SB) reliability REG only: {2 * r / (1 + r):.3f}')
log.close()
