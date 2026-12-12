"""GATE: go-route speed -> career offensive snaps (verdict2 arc 5 / analysis 3), with draft-year (exposure) control.
Sample: WRs with Go-Route Speed, forty, weight (wr_goroute.parquet; undrafted pick = 260, log). HC3, t-based CI; 10k
Freedman-Lane permutation for the main spec. Output: analysis/final/gate/g5_career.txt"""
import numpy as np, pandas as pd, statsmodels.api as sm
rng = np.random.default_rng(2027)
W = pd.read_parquet('analysis/final/goroute/wr_goroute.parquet')
W['seasons'] = 2026 - W.draft_year
W['snaps_ps'] = W.career_offensive_snaps / W.seasons
out = open('analysis/final/gate/g5_career.txt', 'w')
def say(s): print(s); out.write(s + '\n')
def z(v): return (v - v.mean()) / v.std(ddof=1)
def run(d, x, y, ctrl, fe, label, perm=False):
    d = d.dropna(subset=[x, y] + ctrl)
    B = pd.DataFrame({c: z(d[c]) for c in ctrl}, index=d.index)
    if fe: B = B.join(pd.get_dummies(d.draft_year, prefix='y', drop_first=True, dtype=float))
    B = sm.add_constant(B); X = B.copy(); X.insert(1, 'x', z(d[x])); yy = z(d[y])
    f = sm.OLS(yy, X).fit(cov_type='HC3', use_t=True); lo, hi = f.conf_int().loc['x']
    pp = np.nan
    if perm:
        red = sm.OLS(yy, B).fit(); fv, rs = red.fittedvalues.to_numpy(), red.resid.to_numpy(); t0 = f.tvalues['x']; c = 0
        for _ in range(10_000):
            c += abs(sm.OLS(fv + rng.permutation(rs), X).fit(cov_type='HC3').tvalues['x']) >= abs(t0)
        pp = (c + 1) / 10_001
    say(f'  {label:62s} n={len(d)} beta={f.params.x:+.3f} [{lo:+.3f},{hi:+.3f}] p(HC3)={f.pvalues.x:.4f} perm p={pp:.4f}')
say('Go-Route Speed -> career offensive snaps (z), HC3:')
run(W, 'go', 'career_offensive_snaps', ['forty', 'combine_weight', 'log_pick'], False, 'snaps | forty, weight, log pick (D spec)')
run(W, 'go', 'career_offensive_snaps', ['forty', 'combine_weight', 'log_pick'], True, 'snaps | forty, weight, log pick + draft-year FE', perm=True)
run(W, 'go', 'snaps_ps', ['forty', 'combine_weight', 'log_pick'], True, 'snaps per season | forty, weight, log pick + draft-year FE', perm=True)
run(W[W.drafted], 'go', 'career_offensive_snaps', ['forty', 'combine_weight', 'log_pick'], True, 'drafted only, snaps | ... + FE')
run(W, 'forty', 'career_offensive_snaps', ['combine_weight', 'log_pick'], True, 'FORTY -> snaps | weight, log pick + FE (comparison)')
for yr in (2023, 2024, 2025):
    run(W[W.draft_year == yr], 'go', 'career_offensive_snaps', ['forty', 'combine_weight', 'log_pick'], False, f'class {yr} only')
out.close()
