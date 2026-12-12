"""Option B checks: (1) Combine tau -> in-game launch mechanism; (2) tau -> pressure/sack/quick over expected
(team-season, blitz, dropback, alignment controlled); (3) robustness (edge/interior, class, pick, LODO);
(4) drill-derived tau (DL drills) for players without a 40.
Run from project root: .venv\\Scripts\\python.exe analysis\\agents\\debate\\B\\analyze_B.py
"""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.optimize import curve_fit
D = 'data/nfl-big-data-bowl-2027/'; OUT = 'analysis/agents/debate/B/'
rng = np.random.default_rng(11); YD = 0.9144
z = lambda v: (v - v.mean()) / v.std()
P = pd.read_parquet('analysis/agents/sprint/profile_players.parquet')
ru = pd.read_parquet('data/rushers.parquet')
P = P[P.index.isin(ru.index)].copy()
P['grp'] = P.nfl_position.map({'DE': 'EDGE', 'OLB': 'EDGE', 'DT': 'DL', 'NT': 'DL'})

def expo(t, vmax, tau, t0):
    return np.where(t > t0, vmax * (1 - np.exp(-np.clip(t - t0, 0, None) / tau)), 0.0)

# ------------------------------------------------ 1. in-game launch per player
R = pd.read_parquet(OUT + 'game_launch_reps.parquet')
pp = pd.read_csv(D + 'player_play.csv', low_memory=False,
                 usecols=['game_id', 'play_id', 'nfl_id', 'team_abbr', 'lined_up_position', 'player_get_off', 'time_to_pressure',
                          'sack', 'blitzing', 'dropback_duration', 'pass_rushers_encountered'])
R = R.merge(pp[['game_id', 'play_id', 'nfl_id', 'player_get_off']], on=['game_id', 'play_id', 'nfl_id'])
S = [f's{k:02d}' for k in range(26)]
V = R[S].to_numpy()
go = np.clip(np.round(R.player_get_off.to_numpy() * 10).astype(int), 0, 15)
R['g_v05_go'] = V[np.arange(len(V)), np.clip(go + 5, 0, 25)]   # speed 0.5 s after own get-off (reaction removed)
R['g_v10_go'] = V[np.arange(len(V)), np.clip(go + 10, 0, 25)]
R['g_v10'] = R.s10; R['g_v15'] = R.s15
g = R.groupby('nfl_id')
G = g[['g_v05_go', 'g_v10_go', 'g_v10', 'g_v15', 'acc15', 'disp10', 'disp15']].mean().join(g.size().rename('reps'))
# game tau: fit exponential to each player's mean post-get-off curve (aligned at get-off)
al = np.array([np.r_[v[k:], [np.nan] * k] for v, k in zip(V, go)])[:, :16]
R_al = pd.DataFrame(al, index=R.nfl_id)
fits = {}
for nid, d in R_al.groupby(level=0):
    m = d.mean().to_numpy() * YD; t = np.arange(16) / 10
    try:
        p, _ = curve_fit(expo, t, m, p0=[4, 1, -0.2], bounds=([1, 0.1, -1.5], [12, 6, 0.5]), maxfev=20000)
        fits[nid] = dict(g_vmax=p[0], g_tau=p[1])
    except Exception:
        pass
G = G.join(pd.DataFrame(fits).T)
# split-half reliability of game launch measures
def sh(col):
    a, b = [], []
    for nid, d in R.groupby('nfl_id'):
        if len(d) < 100: continue
        i = rng.permutation(len(d)); h = len(d) // 2
        a.append(d[col].iloc[i[:h]].mean()); b.append(d[col].iloc[i[h:]].mean())
    r = np.corrcoef(a, b)[0, 1]; return round(2 * r / (1 + r), 2), len(a)
print('reps', len(R), 'players', R.nfl_id.nunique())
print('game split-half:', {c: sh(c) for c in ['g_v05_go', 'g_v10_go', 'g_v10', 'g_v15', 'acc15', 'disp15']})

# ------------------------------------------------ 2. over-expected outcomes
qb = pp[pp.dropback_duration.notna()].groupby(['game_id', 'play_id']).dropback_duration.max()
gm = pd.read_csv(D + 'games.csv')[['game_id', 'season']]
pr = pp[pp.player_get_off.notna()].drop(columns='dropback_duration').merge(qb.rename('drop'), on=['game_id', 'play_id'], how='left').merge(gm, on='game_id')
pr['pressure'] = pr.time_to_pressure.notna().astype(float)
pr['quick'] = (pr.time_to_pressure <= 2.5).astype(float)
pr['sack'] = pr.sack.fillna(0).astype(float)
pr['blitz'] = pr.blitzing.fillna(False).astype(int)
pr['drop'] = pr['drop'].fillna(pr['drop'].median()).clip(0, 6)
pr['ts'] = pr.team_abbr + pr.season.astype(str)
pr['pos'] = pr.lined_up_position.fillna('NA')
print('pass-rush reps (all players)', len(pr), 'base rates pressure %.3f quick %.3f sack %.4f' % (pr.pressure.mean(), pr.quick.mean(), pr.sack.mean()))
for y in ['pressure', 'quick', 'sack']:
    m = smf.ols(f'{y} ~ C(ts) + C(pos) + blitz + drop + I(drop**2)', pr).fit()
    pr[y + '_oe'] = pr[y] - m.fittedvalues
OE = pr.groupby('nfl_id')[['pressure_oe', 'quick_oe', 'sack_oe']].mean()
# ------------------------------------------------ 4. drill-derived tau (pass-rush / run-and-club / hoop starts)
ct = pd.read_csv(D + 'combine_tracking.csv', usecols=['event_id', 'nfl_id', 'entity_type', 'drill_name', 'time', 's'])
ct = ct[(ct.entity_type == 'PLAYER') & ct.drill_name.isin(['PASS_RUSH_DRILL', 'RUN_AND_CLUB_DRILL', 'RUN_THE_HOOP_DRILL'])].sort_values('time')
dr = []
for (ev, nid, dn), d in ct.groupby(['event_id', 'nfl_id', 'drill_name']):
    s = pd.Series(d.s.to_numpy()).rolling(3, center=True, min_periods=1).mean().to_numpy() * YD
    mv = np.flatnonzero(s > 0.5 * YD)
    if len(mv) == 0: continue
    st = max(mv[0] - 1, 0); seg = s[st:]
    pk = np.argmax(seg[:30]) if len(seg) > 5 else 0
    if pk < 8: continue
    v = seg[:pk + 1]; t = np.arange(len(v)) / 10
    try:
        p, _ = curve_fit(expo, t, v, p0=[v.max(), 0.8, -0.1], bounds=([2, 0.1, -1], [12, 4, 0.5]), maxfev=20000)
    except Exception:
        continue
    dr.append(dict(nfl_id=int(nid), drill=dn, d_tau=p[1], d_vmax=p[0], d_v10=seg[10] if len(seg) > 10 else np.nan, t_pk=pk / 10))
DR = pd.DataFrame(dr)
DR['d_tau_z'] = DR.groupby('drill').d_tau.transform(z)
for dn, d in DR.groupby('drill'):
    two = d.groupby('nfl_id').filter(lambda x: len(x) >= 2).groupby('nfl_id').head(2)
    two = two.assign(k=two.groupby('nfl_id').cumcount()).pivot(index='nfl_id', columns='k', values='d_tau')
    r = np.corrcoef(two[0], two[1])[0, 1] if len(two) > 5 else np.nan
    j = d.groupby('nfl_id').d_tau.mean().to_frame().join(P.tau).dropna()
    print(f'drill {dn}: reps {len(d)}, players {d.nfl_id.nunique()}, test-retest r {r:.2f} (n {len(two)}), r with 40-tau {j.corr().iloc[0,1]:.2f} (n {len(j)}), median t_peak {d.t_pk.median():.1f}s')
P = P.drop(columns=['g_top', 'g_games', 'g_v10', 'g_acc_peak', 'g_routes']).join(G).join(OE).join(DR.groupby('nfl_id').d_tau_z.mean().rename('drill_tau'))
P.to_parquet(OUT + 'rushers_B.parquet')

# ------------------------------------------------ regressions
def inc(y, x='tau', extra='', flt=None, label=None, data=None):
    d = (P if data is None else data)
    d = d[(d.rushes >= 50)] if flt is None else d[flt(d)]
    cols = [y, x, 'forty', 'combine_weight', 'grp'] + [c for c in ['pick', 'getoff'] if c in extra]
    d = d.dropna(subset=cols).copy()
    for c in [y, x, 'forty', 'combine_weight']:
        d[c + '_z'] = d.groupby('grp')[c].transform(z)
    if 'pick' in extra: d['lp'] = np.log(d.pick)
    multi = d.grp.nunique() > 1
    f = f'{y}_z ~ forty_z + combine_weight_z + {x}_z' + (' + C(grp)' if multi else '') + extra.replace('pick', 'lp')
    m = smf.ols(f, d).fit(cov_type='HC3'); b = m.params[x + '_z']; ci = m.conf_int().loc[x + '_z']
    print(f'  {label or y:38s} ~ {x:9s}{extra:12s} b={b:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={m.pvalues[x + "_z"]:.4f} n={len(d)}')
    return dict(outcome=label or y, x=x, extra=extra, b=b, lo=ci[0], hi=ci[1], p=m.pvalues[x + '_z'], n=len(d))
res = []
print('\n=== 1. tau -> in-game launch mechanism (controls forty, weight, grp) ===')
for y in ['getoff', 'g_v05_go', 'g_v10_go', 'g_v10', 'g_v15', 'acc15', 'disp15', 'g_tau', 'g_vmax']:
    res.append(inc(y))
for y in ['g_v10_go', 'g_v15', 'g_tau']:
    res.append(inc(y, x='vmax', label=y + ' (vmax)'))
print('\n=== 2. tau -> over-expected outcomes ===')
for y in ['pressure', 'pressure_oe', 'quick_oe', 'sack_oe']:
    res.append(inc(y)); res.append(inc(y, extra=' + pick')); res.append(inc(y, extra=' + getoff'))
print('\n=== 3. robustness pressure_oe ===')
res.append(inc('pressure_oe', flt=lambda d: (d.rushes >= 50) & (d.grp == 'EDGE'), label='pressure_oe EDGE'))
res.append(inc('pressure_oe', flt=lambda d: (d.rushes >= 50) & (d.grp == 'DL'), label='pressure_oe DL'))
res.append(inc('pressure_oe', flt=lambda d: (d.rushes >= 150), label='pressure_oe rushes>=150'))
for yr in [2023, 2024, 2025]:
    res.append(inc('pressure_oe', flt=lambda d, yr=yr: (d.rushes >= 50) & (d.draft_year == yr), label=f'pressure_oe class {yr}'))
res.append(inc('pressure_oe', flt=lambda d: (d.rushes >= 50) & (d.pick <= 100), label='pressure_oe picks 1-100'))
res.append(inc('pressure_oe', flt=lambda d: (d.rushes >= 50) & (d.pick > 100), label='pressure_oe picks 101+'))
# mediation: does in-game launch carry tau's effect?
res.append(inc('pressure_oe', extra=' + g_v10_go_z', label='pressure_oe +game launch'.strip()) if False else {})
d = P[P.rushes >= 50].dropna(subset=['pressure_oe', 'tau', 'forty', 'combine_weight', 'g_v10_go']).copy()
for c in ['pressure_oe', 'tau', 'forty', 'combine_weight', 'g_v10_go', 'g_v15', 'getoff']:
    d[c + '_z'] = d.groupby('grp')[c].transform(z)
for f in ['pressure_oe_z ~ C(grp)+forty_z+combine_weight_z+tau_z', 'pressure_oe_z ~ C(grp)+forty_z+combine_weight_z+g_v10_go_z',
          'pressure_oe_z ~ C(grp)+forty_z+combine_weight_z+tau_z+g_v10_go_z+getoff_z']:
    m = smf.ols(f, d).fit(cov_type='HC3'); print('  ', f.split('~')[1], {k: (round(m.params[k], 3), round(m.pvalues[k], 4)) for k in m.params.index if k.endswith('_z')}, 'n', len(d))
# LODO: does tau add out-of-sample to forty+weight+grp for pressure_oe
d = P[P.rushes >= 50].dropna(subset=['pressure_oe', 'tau', 'forty', 'combine_weight']).copy()
print('\nLODO pressure_oe (SSE base vs +tau):')
for yr in [2023, 2024, 2025]:
    tr, te = d[d.draft_year != yr], d[d.draft_year == yr]
    sse = []
    for f in ['pressure_oe ~ C(grp)+forty+combine_weight', 'pressure_oe ~ C(grp)+forty+combine_weight+tau']:
        m = smf.ols(f, tr).fit(); sse.append(((te.pressure_oe - m.predict(te)) ** 2).sum())
    print(f'  {yr}: n_test {len(te)}, SSE reduction {100 * (1 - sse[1] / sse[0]):+.1f}%')
print('\n=== 4. drill tau (players without a tracked 40 can be scored?) ===')
print('  rushers 50+ reps:', (P.rushes >= 50).sum(), 'with 40-tau', P[P.rushes >= 50].tau.notna().sum(), 'with drill tau', P[P.rushes >= 50].drill_tau.notna().sum(),
      'drill only', (P[P.rushes >= 50].drill_tau.notna() & P[P.rushes >= 50].tau.isna()).sum())
res.append(inc('pressure_oe', x='drill_tau', label='pressure_oe (drill tau)'))
dd = P[P.rushes >= 50].dropna(subset=['pressure_oe', 'drill_tau', 'combine_weight']).copy()
for c in ['pressure_oe', 'drill_tau', 'combine_weight']: dd[c + '_z'] = dd.groupby('grp')[c].transform(z)
m = smf.ols('pressure_oe_z ~ C(grp)+combine_weight_z+drill_tau_z', dd).fit(cov_type='HC3')
print(f'  drill tau no forty control: b={m.params["drill_tau_z"]:+.3f} p={m.pvalues["drill_tau_z"]:.4f} n={len(dd)}')
pd.DataFrame([r for r in res if r]).to_csv(OUT + 'results_B.csv', index=False)
