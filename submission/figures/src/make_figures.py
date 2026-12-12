"""Final static figures for the submission (fig1-fig7 + table1). Run from the project root:
    .venv\\Scripts\\python.exe submission\\figures\\src\\make_figures.py

Every number printed on a figure is taken from analysis/final/gate/claims_ledger.md (REG games only). Inputs are the
frozen analysis outputs; nothing is re-estimated here except plotting geometry (residuals for the added-variable
plot, the back-transformed WLS line, clip durations), and those are asserted against the ledger values.
Inputs:
  analysis/final/goroute/      wr_goroute.parquet, robustness.csv, psoe_leaderboard.csv, animation_cases.json
  analysis/final/gate/         signal_map_full_reg.csv, peak_speed_rows_reg.csv, specificity_reg.json,
                               g2_goroute_results.csv, g1_db_results.csv
  analysis/final/chain/        sensitivity.csv (opportunity-neutral link 2, plotted without numbers)
  data/.../combine_tracking.csv (BP45 clip durations only)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import statsmodels.api as sm
from figstyle import *

style()
os.makedirs(OUT, exist_ok=True)
GO = FIN + 'goroute/'
GATE = FIN + 'gate/'
W = pd.read_parquet(GO + 'wr_goroute.parquet')
CASES = json.load(open(GO + 'animation_cases.json'))['cases']
FAST_ID, SLOW_ID = CASES[0]['nfl_id'], CASES[1]['nfl_id']          # Palmer, Mitchell


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


# =====================================================================================================  fig1
def fig1():
    L = W.dropna(subset=['c_top', 'go', 'g_top'])
    m = L[['c_top', 'go', 'g_top']].mean()
    assert len(L) == 61
    close(m.c_top, 11.1, .05); close(m.go, 10.2, .05); close(m.g_top, 8.9, .05)
    fig, ax = plt.subplots(figsize=(10, 7.2))
    fig.subplots_adjust(left=0.09, right=0.80, top=0.80, bottom=0.15)
    for _, r in L.iterrows():
        ax.plot([0, 1, 2], r[['c_top', 'go', 'g_top']], color=LGREY, lw=0.9, zorder=1)
    for pid, col in ((FAST_ID, BLUE), (SLOW_ID, VERM)):
        r = W.loc[pid]
        ax.plot([0, 1, 2], r[['c_top', 'go', 'g_top']], color=col, lw=2.8, marker='o', ms=8, zorder=3,
                mec='white', mew=1.2)
        ax.text(2.07, r.g_top + (0.09 if pid == FAST_ID else -0.09), f'{r.display_name}\n{r.forty:.2f} forty',
                color=col, va='center', fontsize=12.5, fontweight='bold', linespacing=1.1)
    ax.plot([0, 1, 2], m.values, color=INK, lw=4, marker='o', ms=11, zorder=4, mec='white', mew=1.5)
    for k, (v, lab) in enumerate(zip(m.values, ['11.1', '10.2', '8.9'])):
        ax.text(k - 0.08, v - 0.06, lab, ha='right', va='top', fontsize=17, fontweight='bold', color=INK)
    ax.text(2.07, m.g_top - 0.42, 'All-WR mean', fontsize=12.5, color=INK, va='center')
    ax.set_xticks([0, 1, 2], ['40-yard dash\n(tracked peak)', 'Combine go route\n(peak)', 'NFL regular season\n(mean per-game max)'])
    ax.set_xlim(-0.35, 2.05); ax.set_ylim(7.2, 12.0)
    ax.set_ylabel('Top speed (yd/s)')
    ax.grid(axis='y', color=XLGREY); ax.set_axisbelow(True)
    header(fig, 'Game speed is closer to go-route speed than to 40 speed',
           'Mean top speed falls from 11.1 yd/s in the 40 to 10.2 on the Combine go route and 8.9 in NFL games.\n'
           'Each grey line is one WR (n = 61). Palmer and Mitchell ran the same forty but split on the go route.')
    footer(fig, 'regular-season games only; game value = mean over games of the per-game max speed')
    save(fig, 'fig1_speed_ladder.png')


# =====================================================================================================  fig2
MEAS = [('peak_speed', 'Peak speed'), ('v10', 'Speed 1.0 s\ninto the move'), ('v05', 'Speed 0.5 s\ninto the move'),
        ('peak_dec', 'Peak\ndeceleration'), ('peak_acc', 'Peak\nacceleration')]


def fig2():
    S = pd.read_csv(GATE + 'signal_map_full_reg.csv')
    S = S[S.transfer_r.notna()].copy()
    assert len(S) == 195 and (S.transfer_q < .05).sum() == 0 and (S.transfer_q < .1).sum() == 2
    close(S.transfer_r.median(), 0.006, .0006)
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.77, bottom=0.14)
    ax.axvline(0, color=DGREY, lw=1.2, zorder=1)
    ypos = {m: len(MEAS) - 1 - i for i, (m, _) in enumerate(MEAS)}
    S['y'] = S.measure.map(ypos) + rng.uniform(-0.27, 0.27, len(S))
    wr_acc = S.drill.str.startswith('WR:') & (S.measure == 'peak_acc')
    go = (S.drill == 'WR:GO_ROUTE_RIGHT') & (S.measure == 'peak_speed')
    box = (S.drill == 'DB:BOX_DRILL') & (S.measure == 'peak_acc')
    base = ~(wr_acc | go | box)
    ax.scatter(S.transfer_r[base], S.y[base], s=46, color=GREY, alpha=0.55, edgecolor='white', lw=0.6, zorder=2,
               label='Other drill-measure tests')
    ax.scatter(S.transfer_r[wr_acc], S.y[wr_acc], s=70, color=VERM, edgecolor='white', lw=0.8, zorder=3,
               label='WR drills, peak acceleration (10 of 13 negative)')
    ax.scatter(S.transfer_r[box], S.y[box], s=150, marker='D', color=VERM, edgecolor=INK, lw=1.2, zorder=4)
    ax.scatter(S.transfer_r[go], S.y[go], s=260, marker='D', color=BLUE, edgecolor=INK, lw=1.4, zorder=5,
               label='WR go route, peak speed')
    g = S[go].iloc[0]; b = S[box].iloc[0]
    pc = S[(S.drill == 'WR:POST_CORNER_ROUTE_RIGHT') & (S.measure == 'peak_acc')].iloc[0]
    close(g.transfer_r, 0.47, .005); close(b.transfer_r, -0.38, .005); close(pc.transfer_r, -0.34, .005)
    ax.annotate('WR go route → game top speed\nr +0.47 [0.27, 0.64], q .098', (g.transfer_r, g.y), (0.50, 4.58),
                fontsize=12.5, color=BLUE, fontweight='bold', ha='center', va='bottom',
                arrowprops=dict(arrowstyle='-', color=BLUE, lw=1.2))
    ax.annotate('DB box drill → game acceleration\nr −0.38, q .098', (b.transfer_r, b.y), (-0.52, b.y + 0.62),
                fontsize=12, color=VERM, ha='center', va='bottom', arrowprops=dict(arrowstyle='-', color=VERM, lw=1.1))
    ax.annotate('WR post-corner (R)\nr −0.34', (pc.transfer_r, pc.y), (-0.58, pc.y - 0.42),
                fontsize=12, color=VERM, ha='center', va='top', arrowprops=dict(arrowstyle='-', color=VERM, lw=1.1))
    fo = S[(S.drill == 'FORTY_YARD_DASH:FORTY_YARD_DASH') & (S.measure == 'peak_speed')].iloc[0]
    close(fo.transfer_r, 0.18, .006)
    ax.scatter([fo.transfer_r], [fo.y], s=110, color=INK, edgecolor='white', lw=1, zorder=4)
    ax.annotate('40-yd dash\nr +0.18', (fo.transfer_r, fo.y), (0.10, 4.58), fontsize=12, color=INK, ha='center',
                va='bottom', arrowprops=dict(arrowstyle='-', color=INK, lw=1))
    ax.set_yticks([len(MEAS) - 1 - i for i in range(len(MEAS))], [l for _, l in MEAS])
    ax.set_ylim(-1.05, len(MEAS) + 0.15)
    ax.set_xlim(-0.75, 0.75)
    ax.set_xlabel('Transfer r: Combine drill measure → same measure in NFL games\n(partial r, adjusted for position and weight)')
    ax.grid(axis='x', color=XLGREY); ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)
    fig.legend(loc='upper left', bbox_to_anchor=(0.14, 0.835), ncol=3, frameon=False, fontsize=12, handletextpad=0.3,
               columnspacing=1.5)
    header(fig, 'Most Combine drills do not transfer; the go route stands out',
           '195 drill → game tests (43 drills × up to 5 measures). Median r is +0.006. With false-discovery control,\n'
           'no test reaches q < .05 and two reach q < .10. The go route was picked from this map after the fact.')
    footer(fig, 'regular-season games only; BH false-discovery q values')
    save(fig, 'fig2_signal_map.png')


# =====================================================================================================  fig3
SHORT = {'WR:GO_ROUTE_RIGHT': 'WR go route', 'FORTY_YARD_DASH:FORTY_YARD_DASH': '40-yd dash',
         'WR:GAUNTLET_DRILL': 'WR gauntlet', 'TE:GAUNTLET_DRILL': 'TE gauntlet', 'THREE_CONE_DRILL:THREE_CONE_DRILL': '3-cone',
         'SHORT_SHUTTLE:SHORT_SHUTTLE': 'Short shuttle', 'DB:BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION': 'DB backpedal 45',
         'OL:OL_PULL_DRILL_FOLD_BLOCK_RIGHT': 'OL fold pull'}


def fig3():
    T = pd.read_csv(GATE + 'peak_speed_rows_reg.csv')
    R = json.load(open(GATE + 'specificity_reg.json'))
    pr = R['primary']
    assert len(T) == 43
    close(pr['slope'], 0.061, .0006); close(pr['p_perm'], .0065, .00006); close(R['secondary']['p_perm_shared'], .13, .005)
    x, y = T.GL.to_numpy(), T.transfer_r.to_numpy()
    f = sm.WLS(np.arctanh(y), sm.add_constant(x), weights=T.n_transfer - 3).fit()
    close(f.params[1], pr['slope'], 1e-6)
    fig, ax = plt.subplots(figsize=(12.5, 8.2))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.78, bottom=0.15)
    ax.axhline(0, color=DGREY, lw=1.1, zorder=0)
    ax.vlines(x, T.transfer_lo, T.transfer_hi, color=LGREY, lw=1.6, zorder=1)
    xx = np.linspace(x.min() - .1, x.max() + .1, 100)
    ax.plot(xx, np.tanh(f.params[0] + f.params[1] * xx), color=INK, lw=2.2, ls='--', zorder=2,
            label='Pre-registered weighted fit')
    go = T.drill.eq('WR:GO_ROUTE_RIGHT').to_numpy()
    fo = T.drill.eq('FORTY_YARD_DASH:FORTY_YARD_DASH').to_numpy()
    ot = ~(go | fo)
    ax.scatter(x[ot], y[ot], s=70, color=GREY, edgecolor='white', lw=1, zorder=3, label='Combine drill (peak speed)')
    ax.scatter(x[fo], y[fo], s=120, color=INK, edgecolor='white', lw=1.2, zorder=4, label='40-yard dash')
    ax.scatter(x[go], y[go], s=260, marker='D', color=BLUE, edgecolor=INK, lw=1.4, zorder=5, label='WR go route')
    off = {'WR:GO_ROUTE_RIGHT': (0, 22), 'FORTY_YARD_DASH:FORTY_YARD_DASH': (0, 40), 'WR:GAUNTLET_DRILL': (-40, 45),
           'TE:GAUNTLET_DRILL': (30, 60), 'THREE_CONE_DRILL:THREE_CONE_DRILL': (0, -60), 'SHORT_SHUTTLE:SHORT_SHUTTLE': (0, 45),
           'DB:BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION': (70, -55), 'OL:OL_PULL_DRILL_FOLD_BLOCK_RIGHT': (-50, 45)}
    for i, d in enumerate(T.drill):
        if d in SHORT:
            ax.annotate(SHORT[d], (x[i], y[i]), xytext=off[d], textcoords='offset points', ha='center',
                        va='bottom' if off[d][1] > 0 else 'top', fontsize=13.5 if go[i] else 11.5,
                        fontweight='bold' if go[i] else 'normal', color=BLUE if go[i] else INK,
                        arrowprops=None if go[i] else dict(arrowstyle='-', color=GREY, lw=0.9, shrinkA=0, shrinkB=5),
                        bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))
    ax.set_xlabel('Game-likeness of the drill (pre-registered score from Combine tracking only:\n'
                  'how close to the player\'s own 40 peak he gets, and how long the run-up is)')
    ax.set_ylabel('Transfer r: drill peak speed → game top speed\n(95% bootstrap CI)')
    ax.grid(axis='y', color=XLGREY); ax.set_axisbelow(True)
    ax.legend(loc='upper left', frameon=False, fontsize=12)
    header(fig, 'Pre-registered: drills that look more like a game sprint transfer more top speed',
           'Slope +0.061 [0.032, 0.091] per unit of game-likeness, permutation p .0065, Spearman ρ 0.35 (43 drills).\n'
           'This holds for top speed only: across all 5 measures the slope is +0.019, permutation p .13 (not supported).\n'
           'Without the go route and the 40 it weakens to permutation p .042.', gap_in=0.45)
    footer(fig, 'regular-season games; transfer r adjusted for position and weight; fit on Fisher z, weights n − 3')
    save(fig, 'fig3_specificity.png')


# =====================================================================================================  fig4
def fig4():
    BASE = ['forty', 'combine_weight']
    S = W.dropna(subset=['go', 'g_top'] + BASE)
    assert len(S) == 63
    Xc = sm.add_constant(S[BASE])
    rx = S.go - sm.OLS(S.go, Xc).fit().fittedvalues
    ry = S.g_top - sm.OLS(S.g_top, Xc).fit().fittedvalues
    sl = np.polyfit(rx, ry, 1)
    close(sl[0], 0.58, .006); close(np.corrcoef(rx, ry)[0, 1], 0.32, .006)
    fig, ax = plt.subplots(figsize=(10.5, 8.0))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.77, bottom=0.14)
    ax.axhline(0, color=LGREY, lw=1); ax.axvline(0, color=LGREY, lw=1)
    col = np.where(S.index == FAST_ID, BLUE, np.where(S.index == SLOW_ID, VERM, GREY))
    sz = np.where(np.isin(S.index, [FAST_ID, SLOW_ID]), 150, 70)
    ax.scatter(rx, ry, s=sz, c=col, alpha=.9, edgecolor='white', lw=1, zorder=3)
    xs = np.linspace(rx.min(), rx.max(), 50)
    ax.plot(xs, np.polyval(sl, xs), color=INK, lw=2.5, zorder=4)
    ax.text(xs[-1], np.polyval(sl, xs[-1]) + 0.05, '+0.58 yd/s game speed\nper +1 yd/s go-route speed', ha='right',
            va='bottom', fontsize=12, color=INK)
    for pid, c, dx, ha in ((FAST_ID, BLUE, -12, 'right'), (SLOW_ID, VERM, 10, 'left')):
        ax.annotate(W.display_name[pid], (rx[pid], ry[pid]), xytext=(dx, -34 if pid == FAST_ID else -20), textcoords='offset points',
                    fontsize=12.5, color=c, fontweight='bold', ha=ha)
    ax.set_xlabel('Go-Route Speed beyond what forty + weight predict (yd/s)')
    ax.set_ylabel('NFL top speed beyond what\nforty + weight predict (yd/s)')
    ax.grid(color=XLGREY); ax.set_axisbelow(True)
    header(fig, 'WRs who beat their forty on the go route also play faster',
           'Standardised β +0.338 [+0.089, +0.586], permutation p .0071, partial r +0.32 [0.11, 0.53].\n'
           'n 63 WRs (classes 2023/2024/2025: 24/24/15). The go route was picked after the fact from 195 tests\n'
           '(q .098), and one go rep is a noisy measure (test-retest on only 7 WRs).', gap_in=0.42)
    footer(fig, 'regular-season games; added-variable plot, both axes residualised on forty and weight; HC3 OLS p .0086')
    save(fig, 'fig4_added_variable.png')


# =====================================================================================================  fig5
def fig5():
    R = pd.read_csv(GO + 'robustness.csv').set_index('label')
    G2 = pd.read_csv(GATE + 'g2_goroute_results.csv').set_index('label')
    rows = []

    def add(sec, lab, src, key, txt=None, primary=False):
        r = src.loc[key]
        rows.append(dict(sec=sec, lab=lab, b=r.beta, lo=r.lo, hi=r.hi, n=int(r.n), txt=txt, primary=primary))
    add('Frozen primary', 'Forty + weight (HC3)', R, 'Primary (forty + weight)', '+0.338', True)
    add('Gate checks', '+ draft-year fixed effects', G2, '+ draft-year fixed effects', '+0.363')
    add('Gate checks', 'Go speed from x/y displacement', G2, 'go speed from x/y displacement', '+0.332')
    add('Gate checks', 'Go speed z-scored within draft year', G2, 'go speed z-scored within draft year', '+0.349')
    for lab, key in [('Forty + weight', 'Forty + weight (common n)'), ('+ tracked-40 peak', '+ tracked-40 peak'),
                     ('+ 10-yd split', '+ 10-yd split'), ('+ height', '+ height'), ('+ log draft pick', '+ log pick'),
                     ('All four added', 'All four added')]:
        add('Extra controls (common n 61)', lab, R, key)
    add('Sample', 'Drafted WRs only', R, 'Drafted only (forty + weight)', '+0.387')
    add('Opportunity-neutral outcome', 'p90 route top speed', R, 'p90 route top speed, all routes', '+0.293')
    add('Opportunity-neutral outcome', 'p90 no-catch routes | plays per game', R, 'p90, no-catch routes | plays/game', '+0.272')
    for c in (2023, 2024, 2025):
        add('By draft class', f'Class {c} only', R, f'Class {c}', {2023: '+0.33', 2024: '+0.075', 2025: '+0.64'}[c])
    add('By draft class', 'Without class 2025', R, 'Without class 2025', '+0.25')
    F = pd.DataFrame(rows)
    close(F.b[0], .338, .0006); close(F.b[F.lab == 'Class 2024 only'].iloc[0], .075, .0006)
    ctl = F[F.sec.str.startswith('Extra')].b
    assert ctl.min() >= .295 and ctl.max() <= .355
    nfail = int((F.lo <= 0).sum())
    fig, ax = plt.subplots(figsize=(11.5, 10.8))
    fig.subplots_adjust(left=0.36, right=0.83, top=0.83, bottom=0.09)
    y, sec_prev, yt = 0, None, []
    for _, r in F.iterrows():
        if r.sec != sec_prev:
            y += 0.55
            ax.text(-0.04, -y, r.sec, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=13,
                    fontweight='bold', color=INK)
            y += 0.85; sec_prev = r.sec
        c = BLUE if r.primary else (VERM if r.lo <= 0 else DGREY)
        ax.plot([r.lo, r.hi], [-y, -y], color=c, lw=2.6, solid_capstyle='round')
        ax.plot(r.b, -y, 'D' if r.primary else 'o', color=c, ms=11 if r.primary else 8, mec='white', mew=1)
        ax.text(-0.04, -y, r.lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=12.2, color=INK)
        txt = r.txt if isinstance(r.txt, str) else f'{r.b:+.2f}'
        ax.text(1.02, -y, txt, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=11.5, color=DGREY)
        ax.text(1.20, -y, f'{r.n}', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=11.5,
                color=DGREY)
        y += 1
    ax.axvline(0, color=INK, lw=1.1); ax.axvline(F.b[0], color=BLUE, lw=1, ls=':')
    ax.set_xlim(-0.6, 1.4); ax.set_ylim(-y + 0.3, -0.1); ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Standardised β of Go-Route Speed on NFL top speed (95% CI)')
    ax.grid(axis='x', color=XLGREY); ax.set_axisbelow(True)
    ax.text(1.02, 1.0, 'β', transform=ax.transAxes, ha='left', va='bottom', fontsize=11.5, color=DGREY,
            fontweight='bold')
    ax.text(1.20, 1.0, 'n', transform=ax.transAxes, ha='left', va='bottom', fontsize=11.5, color=DGREY,
            fontweight='bold')
    header(fig, f'The go-route signal holds in {len(F) - nfail} of {len(F)} specifications;\nsingle draft classes are too small to carry it',
           'Blue = frozen primary. Orange = 95% CI includes 0. Out-of-sample (leave one class out) the gain is weak:\n'
           'SSE reduction 6.6% [−18.5, +29.5].', y=0.985, gap_in=0.40)
    footer(fig, 'regular-season games; HC3 OLS, all variables z-scored; controls forty + weight unless stated')
    save(fig, 'fig5_robustness_forest.png')


# =====================================================================================================  fig6
def bp45_durations():
    cache = FIN + 'figcache/bp45_clip_durations.csv'
    if os.path.exists(cache):
        return pd.read_csv(cache)
    ct = pd.read_csv(D + 'combine_tracking.csv', usecols=['event_id', 'drill_name', 'time', 'draft_year'])
    ct = ct[ct.drill_name == 'BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION']
    ct['time'] = pd.to_datetime(ct.time)
    dur = ct.groupby(['event_id', 'draft_year']).time.agg(lambda t: (t.max() - t.min()).total_seconds()).reset_index()
    os.makedirs(os.path.dirname(cache), exist_ok=True); dur.to_csv(cache, index=False)
    return dur


def fig6():
    from matplotlib.transforms import blended_transform_factory as blend
    dur = bp45_durations()
    med = dur.groupby('draft_year').time.median()
    close(med[2023], 11.5, .051); close(med[2024], 5.9, .051); close(med[2025], 10.0, .051)
    G1 = pd.read_csv(GATE + 'g1_db_results.csv')
    reg = G1[G1.games == 'REG only'].set_index(['test', 'combine'])
    L1 = 'LINK1 BP45 backpedal speed -> game backpedal speed'; PR = 'PRIMARY Combine Drive -> DRIVE+'
    rows = [('Backpedal speed → game backpedal speed', None, None, None, None, None, True),
            ('All classes', *reg.loc[(L1, 'all BP reps'), ['beta', 'lo', 'hi', 'n']], '+0.198, p .043', False),
            ('Without 2024 clips', *reg.loc[(L1, 'excl. 2024 BP45 reps'), ['beta', 'lo', 'hi', 'n']], '+0.079, p .51', False),
            ('2024 class alone', *reg.loc[(L1, 'class 2024 only'), ['beta', 'lo', 'hi', 'n']], '+0.45, p .006', False),
            ('Combine Drive → in-game DRIVE+', None, None, None, None, None, True),
            ('All classes', *reg.loc[(PR, 'all BP reps'), ['beta', 'lo', 'hi', 'n']], '+0.265, p .077', False),
            ('Without 2024 clips', *reg.loc[(PR, 'excl. 2024 BP45 reps'), ['beta', 'lo', 'hi', 'n']], '+0.229, p .16', False)]
    close(rows[1][1], .198, .0006); close(rows[2][1], .079, .0006); close(rows[3][1], .45, .005)
    close(rows[5][1], .265, .0006); close(rows[6][1], .229, .0006)
    fig = plt.figure(figsize=(18, 8.4))
    AX_B, AX_T = 0.13, 0.62                  # bottom, height of all panels
    TY = AX_B + AX_T + 0.035                 # panel-title y
    # (a) clip durations
    ax = fig.add_axes([0.05, AX_B, 0.15, AX_T])
    fig.text(0.012, TY, 'A  2024 drill clips are cut short', fontsize=14.5, fontweight='bold', color=INK)
    rng = np.random.default_rng(3)
    for k, yr in enumerate((2023, 2024, 2025)):
        v = dur.time[dur.draft_year == yr].to_numpy()
        c = VERM if yr == 2024 else GREY
        ax.scatter(k + rng.uniform(-0.22, 0.22, len(v)), v, s=14, color=c, alpha=0.55, lw=0, zorder=2)
        ax.plot([k - 0.32, k + 0.32], [med[yr]] * 2, color=INK, lw=3, zorder=3)
        ax.text(k, max(med[yr], v.max() if yr == 2024 else med[yr] + 2.2) + 0.5, f'{med[yr]:.1f} s', ha='center',
                va='bottom', fontsize=13, fontweight='bold', color=VERM if yr == 2024 else INK, zorder=4)
    ax.set_xticks([0, 1, 2], ['2023', '2024', '2025']); ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 17)
    ax.set_ylabel('Backpedal-45 clip length per rep (s)'); ax.set_xlabel('Combine class')
    ax.grid(axis='y', color=XLGREY); ax.set_axisbelow(True)
    # (b) forest
    ax = fig.add_axes([0.47, AX_B, 0.115, AX_T])
    fig.text(0.245, TY, 'B  Without 2024 clips, the DB link is gone', fontsize=14.5, fontweight='bold', color=INK)
    tl = blend(fig.transFigure, ax.transData)
    y = 0
    for lab, b, lo, hi, n, txt, head in rows:
        if head:
            y += 0.4
            ax.text(0.245, -y, lab, transform=tl, ha='left', va='center', fontsize=12.5, fontweight='bold', color=INK)
            y += 0.8; continue
        c = VERM if lo <= 0 else (GREY if '2024 class' in lab else DGREY)
        ax.plot([lo, hi], [-y, -y], color=c, lw=2.6, solid_capstyle='round')
        ax.plot(b, -y, 'o', color=c, ms=9, mec='white', mew=1)
        ax.text(0.26, -y, lab, transform=tl, ha='left', va='center', fontsize=12.2, color=INK)
        ax.text(0.592, -y, f'{txt}\nn {int(n)}', transform=tl, ha='left', va='center', fontsize=11, color=DGREY,
                linespacing=1.1)
        y += 1
    ax.axvline(0, color=INK, lw=1.1)
    ax.set_ylim(-y + 0.4, 0); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlim(-0.4, 0.85); ax.set_xticks([0, 0.4, 0.8], ['0', '0.4', '0.8'])
    ax.set_xlabel('Standardised β (95% CI)')
    ax.grid(axis='x', color=XLGREY); ax.set_axisbelow(True)
    # (c) reps to trust
    ax = fig.add_axes([0.805, AX_B, 0.18, AX_T])
    fig.text(0.665, TY, 'C  Reps needed to trust one Combine score', fontsize=14.5, fontweight='bold', color=INK)
    tl = blend(fig.transFigure, ax.transData)
    R75 = [('40-yard dash, peak speed', 0.27, 0.21, 0.35, 'n 375'),
           ('WR gauntlet, peak speed', 1.8, 1.1, 3.4, 'n 93'),
           ('WR go route (2 parallel forms)', 7.6, 4.6, 15.8, 'test-retest only n 7'),
           ('DB backpedal 45, Drive', 11.4, 4.7, 320, 'n 119'),
           ('  … without 2024 clips', 17.6, 4.0, np.inf, 'n 70')]
    XMAX = 400
    for k, (lab, v, lo, hi, n) in enumerate(R75):
        c = VERM if (hi > 100) else (BLUE if 'go route' in lab else DGREY)
        hi_ = min(hi, XMAX)
        ax.plot([lo, hi_], [-k, -k], color=c, lw=2.6, solid_capstyle='round')
        if not np.isfinite(hi):
            ax.annotate('', (XMAX * 1.35, -k), (XMAX * 0.8, -k), arrowprops=dict(arrowstyle='-|>', color=c, lw=2.4))
        ax.plot(v, -k, 'o', color=c, ms=9, mec='white', mew=1)
        ax.text(v, -k + 0.17, f'{v:g}', ha='center', va='bottom', fontsize=12, fontweight='bold', color=c)
        ax.text(0.665, -k, lab, transform=tl, ha='left', va='bottom', fontsize=12, color=INK)
        ax.text(0.665, -k - 0.05, n, transform=tl, ha='left', va='top', fontsize=10.5, color=DGREY)
    ax.axvline(1, color=GREY, lw=1, ls=':')
    ax.text(1.08, 0.62, 'one rep', fontsize=10.5, color=GREY, va='center')
    ax.set_xscale('log'); ax.set_xlim(0.15, XMAX * 1.5)
    ax.set_xticks([0.25, 1, 4, 16, 64, 256], ['0.25', '1', '4', '16', '64', '256']); ax.minorticks_off()
    ax.set_ylim(-len(R75) + 0.45, 0.8); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlabel('Reps for reliability 0.75 (95% CI)')
    ax.grid(axis='x', color=XLGREY); ax.set_axisbelow(True)
    header(fig, 'Data-trap warning: the DB backpedal signal rests on truncated 2024 clips',
           'Backpedal-45 clips run a median 5.9 s in 2024 vs 11.5 s (2023) and 10.0 s (2025). The backpedal-speed link '
           '(β +0.198, p .043) falls to p .51 without them.\nThe drill would need about 11–18 reps to measure a DB '
           'reliably; the two Combine reps are mirror images (one break each way), not repeats.', gap_in=0.44)
    footer(fig, 'regular-season games; DB models adjust for position and weight (HC3); go-route R75 uses comeback + '
                'post-corner stems as parallel forms')
    save(fig, 'fig6_db_panel.png')

# =====================================================================================================  fig7
def box(ax, x, y, w, h, text, fc, ec, tc=INK, fs=13):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.04',
                                fc=fc, ec=ec, lw=2, transform=ax.transAxes, zorder=2))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=tc, transform=ax.transAxes, zorder=3,
            fontweight='bold', linespacing=1.15)


def fig7():
    R = pd.read_csv(GO + 'robustness.csv').set_index('label')
    SE = pd.read_csv(FIN + 'chain/sensitivity.csv')
    on = SE[(SE.label == 'route p90 per-route top (opportunity-neutral)') & SE.Y.isin(['yprr', 'tprr', 'soe'])].set_index('Y')
    assert (on.b_lo < 0).all() and (on.b_hi > 0).all()           # all three CIs include 0 (ledger: all null)
    fig = plt.figure(figsize=(13, 9.6))
    # schematic
    ax0 = fig.add_axes([0.02, 0.62, 0.96, 0.20]); ax0.axis('off')
    box(ax0, 0.13, 0.5, 0.20, 0.62, 'Combine\ngo-route speed', '#E5F0F8', BLUE)
    box(ax0, 0.50, 0.5, 0.20, 0.62, 'NFL play speed\n(regular season)', '#E5F0F8', BLUE)
    box(ax0, 0.86, 0.5, 0.20, 0.62, 'Receiving production\nand career snaps', '#F4F4F4', GREY, tc=DGREY)
    ax0.add_patch(FancyArrowPatch((0.235, 0.5), (0.395, 0.5), transform=ax0.transAxes, arrowstyle='-|>',
                                  mutation_scale=28, lw=3, color=BLUE))
    ax0.text(0.315, 0.86, 'HOLDS', ha='center', fontsize=13, fontweight='bold', color=BLUE, transform=ax0.transAxes)
    ax0.add_patch(FancyArrowPatch((0.605, 0.5), (0.755, 0.5), transform=ax0.transAxes, arrowstyle='-|>',
                                  mutation_scale=28, lw=3, color=GREY, ls='--'))
    ax0.text(0.685, 0.86, 'BREAKS', ha='center', fontsize=13, fontweight='bold', color=VERM, transform=ax0.transAxes)
    ax0.plot([0.665, 0.705], [0.36, 0.64], color=VERM, lw=4, transform=ax0.transAxes)
    ax0.plot([0.665, 0.705], [0.64, 0.36], color=VERM, lw=4, transform=ax0.transAxes)
    # forest
    ax = fig.add_axes([0.40, 0.10, 0.44, 0.48])
    rows = [('Link 1: Combine → NFL play speed', None),
            ('Go-Route Speed → mean per-game top speed', (R.loc['Primary (forty + weight)', ['beta', 'lo', 'hi']], '+0.338, p .0086', 'n 63', BLUE)),
            ('Go-Route Speed → p90 route top speed', (R.loc['p90 route top speed, all routes', ['beta', 'lo', 'hi']], '+0.293, p .0033', 'n 66', BLUE)),
            ('Link 2: NFL play speed → production', None),
            ('Route top speed → yards per route run', ((on.b['yprr'], on.b_lo['yprr'], on.b_hi['yprr']), 'CI includes 0', 'n 68', GREY)),
            ('Route top speed → targets per route', ((on.b['tprr'], on.b_lo['tprr'], on.b_hi['tprr']), 'CI includes 0', 'n 68', GREY)),
            ('Route top speed → separation over exp.', ((on.b['soe'], on.b_lo['soe'], on.b_hi['soe']), 'CI includes 0', 'n 68', GREY)),
            ('Combine → career and role', None),
            ('Go-Route Speed → career snaps', ((0.116, -0.029, 0.261), '+0.116, p .12', 'n 88', GREY)),
            ('Go-Route Speed → share of routes that are GO', ((-0.01, -0.21, 0.23), 'r −0.01', 'n 64', GREY))]
    y = 0
    for lab, v in rows:
        if v is None:
            y += 0.35
            ax.text(-0.03, -y, lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=13,
                    fontweight='bold', color=INK)
            y += 0.8; continue
        (b, lo, hi), txt, n, c = v
        ax.plot([lo, hi], [-y, -y], color=c, lw=2.8, solid_capstyle='round')
        ax.plot(b, -y, 'o', color=c, ms=10, mec='white', mew=1)
        ax.text(-0.03, -y, lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=12, color=INK)
        ax.text(1.02, -y, f'{txt}\n{n}', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=11,
                color=DGREY, linespacing=1.05)
        y += 1
    ax.axvline(0, color=INK, lw=1.1)
    ax.set_xlim(-0.65, 0.75); ax.set_ylim(-y + 0.3, 0); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlabel('Standardised coefficient (95% CI)')
    ax.grid(axis='x', color=XLGREY); ax.set_axisbelow(True)
    header(fig, 'Where the chain breaks: faster go routes mean faster NFL play, not more production',
           'Link 2 uses an opportunity-neutral speed (90th percentile per route), so busier WRs do not look faster just '
           'by running more routes.\nWith draft year controlled, there is no career-snaps effect. '
           'Play speed itself is the outcome we claim.', gap_in=0.44)
    footer(fig, 'regular-season games; HC3 OLS on z-scores with position/weight controls (career: + forty, log pick, draft year)')
    save(fig, 'fig7_chain.png')


# =====================================================================================================  table1
def table1():
    Q = pd.read_csv(GO + 'psoe_leaderboard.csv')
    assert len(Q) == 68
    L = Q[Q.go_route_speed.notna() & (Q.games >= 8)].sort_values('psoe', ascending=False).reset_index(drop=True)
    L['rank'] = np.arange(1, len(L) + 1)
    show = pd.concat([L.head(10), L.tail(5)])
    cells = [[str(r['rank']), r.player, str(int(r.draft_year)), f'{r.psoe:+.2f}', f'[{r.lo80:+.2f}, {r.hi80:+.2f}]',
              f'{r.go_route_speed:.2f}', f'{r.forty:.2f}', 'UDFA' if pd.isna(r.pick) else str(int(r.pick)), str(int(r.games))]
             for _, r in show.iterrows()]
    cells = [[c.replace('-', '−') for c in row] for row in cells]
    cells = cells[:10] + [['', '…', '', '', '', '', '', '', '']] + cells[10:]
    cols = ['Rank', 'WR', 'Class', 'PSOE\n(yd/s)', '80% interval', 'Go-Route\nSpeed', 'Forty (s)', 'Pick', 'Games*']
    fig, ax = plt.subplots(figsize=(13, 8.0)); ax.axis('off')
    fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.10)
    tb = ax.table(cellText=cells, colLabels=cols, loc='upper center', cellLoc='center',
                  colWidths=[0.06, 0.22, 0.07, 0.09, 0.16, 0.10, 0.08, 0.08, 0.08])
    tb.auto_set_font_size(False); tb.set_fontsize(13); tb.scale(1, 1.9)
    hl = {CASES[0]['name'], CASES[1]['name']}
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor('white')
        if r == 0:
            cell.set_facecolor(DGREY); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
            cell.set_height(cell.get_height() * 1.45)
        else:
            nm = cells[r - 1][1]
            cell.set_facecolor('#E5F0F8' if r <= 10 and r % 2 else ('#FBE9DF' if r >= 12 and r % 2 == 0 else 'white'))
            if nm in hl:
                cell.get_text().set_fontweight('bold')
        if c == 1 and r > 0:
            cell.get_text().set_ha('left'); cell._loc = 'left'
    header(fig, 'Play Speed over Expected (PSOE): who plays faster than his forty and weight predict',
           'Top 10 and bottom 5 of the WRs with a Combine go rep and at least 8 qualifying games. PSOE = season route\n'
           'top speed minus the forty + weight prediction, shrunk toward 0 (within-player game SD 0.47 yd/s, '
           'between-player τ 0.20).', gap_in=0.42)
    fig.text(0.012, 0.05, 'Go-Route Speed and PSOE correlate r +0.32 (n 60). PSOE does not predict receiving production. '
             '*Games = regular-season games with at least 10 routes.', fontsize=11.5, color=DGREY)
    footer(fig, 'regular-season games with >= 10 routes; empirical-Bayes shrinkage; 68 WRs ranked in total')
    save(fig, 'table1_psoe_leaderboard.png')


if __name__ == '__main__':
    which = sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6', 'fig7', 'table1']
    for w in which:
        globals()[w]()
