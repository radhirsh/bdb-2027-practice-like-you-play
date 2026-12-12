"""Mono-exponential sprint profile (Samozino/Morin) fitted to every tracked Combine 40-yard dash attempt.

v(t) = vmax * (1 - exp(-(t - t0) / tau)) for t > t0, else 0.   t0 = small time offset (trace onset vs true start).
a0 = vmax / tau; relative Pmax = vmax * a0 / 4 (W/kg); F0 = mass * a0 (N); Pmax = F0 * vmax / 4 (W).
Aerodynamic drag is ignored (simple Samozino form). Units converted to SI (yd -> m, lb -> kg).
Window: first frame of movement (s > 0.3 yd/s, minus 1 frame) to the finish line. All attempts run in +x from a start
line at x = 10 (trace x-min median 10.7, x-max median 51.1), so the finish is the first frame with x >= 50 yd.
Traces start with the runner already moving (first-frame speed median ~0.63 yd/s), which the free offset t0 absorbs.
Run from project root:  .venv\\Scripts\\python.exe analysis\\agents\\sprint\\fit_profile.py
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

D = 'data/nfl-big-data-bowl-2027/'
OUT = 'analysis/agents/sprint/'
YD = 0.9144; LB = 0.45359237; HZ = 10


def model(t, vmax, tau, t0):
    return np.where(t > t0, vmax * (1 - np.exp(-np.clip(t - t0, 0, None) / tau)), 0.0)


ct = pd.read_csv(D + 'combine_tracking.csv')
ct = ct[(ct.entity_type == 'PLAYER') & (ct.drill_type == 'FORTY_YARD_DASH')].sort_values('time')
cr = pd.read_csv(D + 'combine_results.csv').set_index('nfl_id')

rows = []
for (ev, pid), d in ct.groupby(['event_id', 'nfl_id']):
    s = d.s.to_numpy() * YD; x = d.x.to_numpy() * YD; y = d.y.to_numpy() * YD
    mv = np.flatnonzero(s > 0.3 * YD)
    rec = dict(event_id=ev, nfl_id=int(pid), attempt_time=d.time.iloc[0], n_frames=len(d), ok=False)
    if len(mv) == 0:
        rows.append(rec); continue
    st = max(mv[0] - 1, 0)
    end = np.flatnonzero(x[st:] >= 50 * YD)
    rec['s_first'] = s[0] / YD
    if len(end) == 0:
        rec['fail'] = 'no_finish'; rows.append(rec); continue
    v = s[st:st + end[0] + 1]; t = np.arange(len(v)) / HZ
    try:
        p, cov = curve_fit(model, t, v, p0=[v.max(), 1.2, -0.1],
                           bounds=([3, 0.2, -1.0], [14, 4.0, 0.5]), maxfev=20000)
    except Exception as e:  # noqa
        rec['fail'] = 'fit'; rows.append(rec); continue
    res = v - model(t, *p)
    vmax, tau, t0 = p
    a0 = vmax / tau
    mass = cr.combine_weight.get(pid, np.nan) * LB
    rec.update(ok=True, vmax=vmax, tau=tau, t0=t0, a0=a0, prel=vmax * a0 / 4, F0=mass * a0,
               Pmax=mass * a0 * vmax / 4, mass=mass, r2=1 - (res ** 2).sum() / ((v - v.mean()) ** 2).sum(),
               rmse=np.sqrt((res ** 2).mean()), n_fit=len(v), v_end=v[-1], v_obs_max=v.max(),
               se_vmax=np.sqrt(cov[0, 0]), se_tau=np.sqrt(cov[1, 1]),
               t40_fit=t[-1] - t0)  # crude model time to 40 from fitted onset
    rows.append(rec)

f = pd.DataFrame(rows)
if 'fail' not in f:
    f['fail'] = None
# QC: good fit and parameters not on optimiser bounds
f['qc'] = f.ok & (f.r2 >= 0.98) & (f.rmse <= 0.5) & f.vmax.between(3.01, 13.99) & f.tau.between(0.21, 3.99) \
    & f.t0.between(-0.99, 0.49)
f.to_parquet(OUT + 'profile_attempts.parquet')
ok = f[f.ok]
print(f'attempts {len(f)}, fitted {len(ok)}, players {ok.nfl_id.nunique()}; failures: {f.fail.value_counts().to_dict()}; '
      f'pass QC {f.qc.sum()} ({f[f.qc].nfl_id.nunique()} players)')
print('fit quality: R2 median %.4f (IQR %.4f-%.4f, min %.3f); RMSE median %.3f m/s (IQR %.3f-%.3f, max %.3f)' % (
    ok.r2.median(), ok.r2.quantile(.25), ok.r2.quantile(.75), ok.r2.min(),
    ok.rmse.median(), ok.rmse.quantile(.25), ok.rmse.quantile(.75), ok.rmse.max()))
print('t0 offset median %.2f s (IQR %.2f..%.2f); share at bounds %.3f' % (
    ok.t0.median(), ok.t0.quantile(.25), ok.t0.quantile(.75), ((ok.t0 <= -0.99) | (ok.t0 >= 0.49)).mean()))
print(ok[['vmax', 'tau', 'a0', 'prel', 'F0', 'Pmax', 't0', 'r2', 'rmse']].describe().round(3).to_string())

