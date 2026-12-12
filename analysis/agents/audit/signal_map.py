"""Combine tracking signal map: reliability x transfer x incremental value for every drill x measure.

Inputs : combine_attempts.parquet, game_player_play.parquet (this folder), players.csv, combine_results.csv
Outputs: signal_map.csv, signal_map_full.csv, signal_map.png (this folder)
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/agents/audit/'
rng = np.random.default_rng(2027)
NB = 2000
MEAS = ['peak_speed', 'v05', 'v10', 'peak_acc', 'peak_dec', 'duration', 'mean_speed', 'n_turns', 'path_eff']
ANALOG = {'peak_speed': 'g_top', 'v05': 'g_v05', 'v10': 'g_v10', 'peak_acc': 'g_acc', 'peak_dec': 'g_dec'}

pl = pd.read_csv(D + 'players.csv'); cr = pd.read_csv(D + 'combine_results.csv')
POS = {'WR': 'WR', 'TE': 'TE', 'CB': 'CB', 'DB': 'CB', 'FS': 'S', 'SS': 'S', 'T': 'T', 'G': 'IOL', 'C': 'IOL',
       'DT': 'DT', 'NT': 'DT', 'DE': 'EDGE', 'OLB': 'EDGE', 'ILB': 'LB', 'MLB': 'LB', 'RB': 'RB', 'FB': 'RB'}
P = pl.merge(cr, on=['nfl_id', 'draft_year'], how='left').set_index('nfl_id')
P['pos'] = P.nfl_position.map(POS).fillna('OTHER')
P['fam'] = P.combine_position.fillna(P.nfl_position.map({'CB': 'DB', 'FS': 'DB', 'SS': 'DB', 'T': 'OL', 'G': 'OL',
                                                          'C': 'OL', 'DT': 'DL', 'NT': 'DL', 'DE': 'DL'}))

# ---------------- game analogues per player ----------------
G = pd.read_parquet(OUT + 'game_player_play.parquet')
gtop = G.groupby(['nfl_id', 'game_id']).top.max().groupby('nfl_id').agg(['mean', 'size'])
p90 = lambda v: np.nanpercentile(v, 90) if v.notna().sum() >= 50 else np.nan
GP = pd.DataFrame({'g_top': gtop['mean'].where(gtop['size'] >= 5), 'n_games': gtop['size'],
                   'n_plays': G.groupby('nfl_id').size()})
for c in ['v05', 'v10', 'acc', 'dec']:
    GP['g_' + c] = G.groupby('nfl_id')[c].agg(p90)
# game-side reliability: odd vs even games, Spearman-Brown
G['half'] = G.game_id.rank(method='dense').astype(int) % 2
grel = {}
for c in ['top', 'v05', 'v10', 'acc', 'dec']:
    f = (lambda v: v.max()) if c == 'top' else p90
    if c == 'top':
        h = G.groupby(['nfl_id', 'game_id', 'half']).top.max().groupby(['nfl_id', 'half']).mean().unstack()
    else:
        h = G.groupby(['nfl_id', 'half'])[c].agg(lambda v: np.nanpercentile(v, 90) if v.notna().sum() >= 25 else np.nan).unstack()
    h = h.dropna(); r = np.corrcoef(h[0], h[1])[0, 1]
    grel['g_' + c] = (2 * r / (1 + r), len(h))
print('game-measure reliability (odd/even games, Spearman-Brown):', {k: (round(v[0], 2), v[1]) for k, v in grel.items()})

# ---------------- combine attempts ----------------
A = pd.read_parquet(OUT + 'combine_attempts.parquet')
npl = A.groupby('drill').nfl_id.nunique()
drills = npl[npl >= 40].index
A = A[A.drill.isin(drills)].copy()
for c in MEAS:
    A[c + '_z'] = A.groupby('drill')[c].transform(lambda v: (v - v.mean()) / v.std())
# reliability is computed on values centred within drill x position group, so that multi-position drills
# (40, shuttle, 3-cone) do not get credit for OL-vs-WR differences
A['pos'] = A.nfl_id.map(P.pos)
for c in MEAS:
    A[c + '_pc'] = A[c] - A.groupby(['drill', 'pos'])[c].transform('mean')


def icc21(Y):
    """Two-way random, absolute agreement, single measure. Y: n x k."""
    n, k = Y.shape
    gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def boot_r(x, y, n=NB):
    r = np.corrcoef(x, y)[0, 1]
    bs = np.empty(n)
    for b in range(n):
        i = rng.integers(0, len(x), len(x))
        bs[b] = np.corrcoef(x[i], y[i])[0, 1]
    p = max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / n)
    return r, np.nanpercentile(bs, [2.5, 97.5]), p


def resid(v, X):
    return sm.OLS(v, X).fit().resid.to_numpy()


rows = []
kf_seeds = range(20)
for dr in drills:
    a = A[A.drill == dr]
    k_mean = a.groupby('nfl_id').size().mean()
    two = a[a.attempt_no <= 2]
    rep_ids = two.groupby('nfl_id').size()
    rep_ids = rep_ids[rep_ids == 2].index
    pm = a.groupby('nfl_id')[[c + '_z' for c in MEAS]].mean()
    fam = P.loc[pm.index, 'fam'].mode().iloc[0]
    for c in MEAS:
        row = dict(drill=dr, measure=c, n_players=a.nfl_id.nunique(), family=fam, attempts_per_player=round(k_mean, 2))
        # ---- reliability ----
        if len(rep_ids) >= 30:
            Y = two[two.nfl_id.isin(rep_ids)].pivot(index='nfl_id', columns='attempt_no', values=c + '_pc').to_numpy()
            i1 = icc21(Y)
            bs = []
            for _ in range(NB):
                bs.append(icc21(Y[rng.integers(0, len(Y), len(Y))]))
            sb = lambda r: k_mean * r / (1 + (k_mean - 1) * r)
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            row.update(rel_source='test-retest', n_rel=len(Y), icc21=i1, reliability=sb(i1), rel_lo=sb(lo), rel_hi=sb(hi))
        else:
            # proxy: same measure (within-drill z) on this drill vs the player's mean on the other drills of the
            # same drill_type -- a parallel-forms lower bound, not test-retest
            dt = a.drill_type.iloc[0]
            oth = A[(A.drill_type == dt) & (A.drill != dr)].groupby('nfl_id')[c + '_pc'].mean()
            j = a.groupby('nfl_id')[[c + '_pc']].mean().join(oth.rename('o'), how='inner').dropna()
            if len(j) >= 30 and dt.startswith('SKILL'):
                r, ci, _ = boot_r(j[c + '_pc'].to_numpy(), j.o.to_numpy(), 1000)
                row.update(rel_source='cross-drill proxy', n_rel=len(j), icc21=np.nan, reliability=r,
                           rel_lo=ci[0], rel_hi=ci[1])
            else:
                row.update(rel_source='not estimable', n_rel=0, icc21=np.nan, reliability=np.nan)
        # ---- transfer + incremental value ----
        g = ANALOG.get(c)
        row['game_measure'] = g
        if g:
            d = pm[[c + '_z']].join(GP[[g]]).join(P[['pos', 'combine_weight', 'forty']]).dropna(
                subset=[c + '_z', g, 'combine_weight'])
            d = d[d.groupby('pos').pos.transform('size') >= 5]
            row['n_transfer'] = len(d)
            if len(d) >= 25:
                X = pd.get_dummies(d.pos, drop_first=True, dtype=float).assign(w=d.combine_weight)
                X = sm.add_constant(X)
                rx, ry = resid(d[c + '_z'], X), resid(d[g], X)
                r, ci, p = boot_r(rx, ry)
                row.update(transfer_r=r, transfer_lo=ci[0], transfer_hi=ci[1], transfer_p=p)
                dd = d.dropna(subset=['forty'])
                row['n_incr'] = len(dd)
                if len(dd) >= 25:
                    Xb = pd.get_dummies(dd.pos, dtype=float).assign(w=dd.combine_weight, f=dd.forty)
                    Xf = Xb.assign(m=dd[c + '_z'])
                    y = dd[g].to_numpy()
                    dl = []
                    for sd in kf_seeds:
                        pb = np.empty(len(y)); pf = np.empty(len(y))
                        for tr, te in KFold(5, shuffle=True, random_state=sd).split(y):
                            pb[te] = LinearRegression().fit(Xb.iloc[tr], y[tr]).predict(Xb.iloc[te])
                            pf[te] = LinearRegression().fit(Xf.iloc[tr], y[tr]).predict(Xf.iloc[te])
                        sst = ((y - y.mean()) ** 2).sum()
                        dl.append((((y - pb) ** 2).sum() - ((y - pf) ** 2).sum()) / sst)
                    row.update(delta_R2=np.mean(dl), dR2_lo=np.percentile(dl, 2.5), dR2_hi=np.percentile(dl, 97.5))
        rows.append(row)

S = pd.DataFrame(rows)
m = S.transfer_p.notna()
S.loc[m, 'transfer_q'] = multipletests(S.loc[m, 'transfer_p'], method='fdr_bh')[1]
S['rel_tier'] = pd.cut(S.reliability, [-np.inf, 0.4, 0.7, np.inf], labels=['noise', 'moderate', 'reliable'],
                       right=False).astype(str).replace('nan', 'n/a')


def klass(r):
    if pd.isna(r.reliability):
        base = 'reliability not estimable'
        return base if pd.isna(r.get('transfer_r')) else base + (' / transfers' if r.transfer_lo > 0 else ' / no transfer')
    tag = '' if r.rel_source == 'test-retest' else ' (proxy)'
    if r.reliability < 0.4:
        return 'noise' + tag
    if pd.isna(r.game_measure):
        return 'repeatable, no game analogue' + tag
    if pd.isna(r.get('transfer_r')):
        return 'repeatable, too few game players' + tag
    if r.transfer_lo > 0:
        return 'trust' + tag
    return "repeatable but doesn't transfer" + tag


S['class'] = S.apply(klass, axis=1)
f2 = lambda lo, hi: np.where(pd.isna(lo), '', '[' + pd.Series(lo).round(2).astype(str) + ', ' + pd.Series(hi).round(2).astype(str) + ']')
S['rel_CI'] = f2(S.rel_lo.to_numpy(), S.rel_hi.to_numpy())
S['transfer_CI'] = f2(S.transfer_lo.to_numpy(), S.transfer_hi.to_numpy())
S.round(4).to_csv(OUT + 'signal_map_full.csv', index=False)
S[['drill', 'measure', 'n_players', 'reliability', 'rel_CI', 'transfer_r', 'transfer_CI', 'delta_R2', 'class',
   'rel_source', 'n_rel', 'icc21', 'family', 'game_measure', 'n_transfer', 'transfer_q', 'n_incr']].round(3).to_csv(
    OUT + 'signal_map.csv', index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_rows', 600)
print(S['class'].value_counts().to_string())
print(S.groupby(['rel_source', 'measure']).reliability.median().unstack().round(2).to_string())
print(S[S.rel_source == 'test-retest'][['drill', 'measure', 'n_rel', 'icc21', 'reliability', 'rel_CI', 'transfer_r',
                                         'transfer_CI', 'n_transfer', 'delta_R2', 'class']].round(2).to_string())
print(S[S.transfer_r.notna()].sort_values('transfer_r', ascending=False)[
    ['drill', 'measure', 'reliability', 'rel_source', 'transfer_r', 'transfer_CI', 'transfer_q', 'n_transfer',
     'delta_R2', 'dR2_lo', 'n_incr', 'class']].round(3).to_string())
