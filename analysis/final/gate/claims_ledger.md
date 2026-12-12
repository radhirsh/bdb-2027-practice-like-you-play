# Claims ledger (GATE, 2026-12-12)

Allowed claims for the writeup. Every number here has been checked against **regular-season (REG) games only**. Paths are relative to the project root. Gate scripts are in `analysis/final/gate/`: `g1_db_reg_trunc.py`, `g2_goroute_checks.py`, `g3_signalmap_specificity_reg.py`, `g4_attempts.py`, `g5_career.py`. Their outputs are the `.txt`, `.csv` and `.json` files next to them.

## Gate findings (what changed)
1. **REG filter.** `goroute.py` and `chain.py` already filter on `season_type == 'REG'`. The gate rebuilt `g_top` from the cache and it matches the frozen file exactly (max diff 0; n 76).
   - **Not REG-compliant:**
     - The DB game pipeline (`agents/db/game_db.py`, which feeds `db_transfer.py`, `final/primary`, chain link 1, `final/outcome` and `final/visual`).
     - The audit signal map (`agents/audit/signal_map.py`, which feeds `final/specificity`).
   - About 21% of DB transitions were preseason or postseason (PRE 4,860 + POST 1,494 out of 30,734).
   - All of these were re-run on REG. The REG numbers below replace the old ones.
2. **2025 grid.** Go-route speed does not differ by year (Kruskal-Wallis p .15; medians 10.31 / 10.08 / 10.12 yd/s).
   - The `s` channel matches the speed computed from x/y displacement (ratio 1.00 every year; r 0.993 between the two go-speed versions).
   - The COMEBACK route ends about 10 yd deeper in 2025 (median x1 50.1 vs 40.1–40.3). This touches only the parallel-forms reliability, which uses the comeback stem.
3. **2024 BP45 truncation** is confirmed: median clip 5.9 s in 2024 vs 11.5 s (2023) and 10.0 s (2025).
4. **Attempt semantics.**
   - Every `event_id` holds exactly one player (1,667 / 1,667).
   - The raw `attempt` column is a station/queue counter (GO_ROUTE values 10–13; DB gauntlet values 10–12). It is not a personal rep number.
   - All pipelines number each player's reps by time order instead, so the repeats are genuine:

| Drill | Players with 2 reps | Gap between reps (median, range) | Direction |
|---|---|---|---|
| Forty | 375 | 18.1 min (7.1–31.7) | same |
| BP45 | 119 | 6.8 min (4.2–8.3) | one break each side, mirrored |
| WR gauntlet | 93 | 4.7 min (3.2–6.5) | run once each way, mirrored |
| GO route | 7 | 2.4 min (1.9–3.1) | same |

## ALLOWED CLAIMS

### A. Go-Route Speed: the headline (REG; survives every gate check)
| Claim | Number | Source |
|---|---|---|
| Frozen primary: z(g_top) ~ z(go) + z(forty) + z(weight), WRs, HC3 | β **+0.338 [+0.089, +0.586]**, p(HC3) .0086, **p(OLS) .011**, Freedman-Lane permutation p **.0071** (10k), partial r +0.32 (bootstrap [0.11, 0.53]), **n 63** WRs (2023: 24, 2024: 24, 2025: 15) | goroute/results.txt; reproduced in gate/g2_goroute.txt |
| Raw units | +0.58 yd/s game top speed per 1 yd/s go-route speed | goroute/results.txt |
| + draft-year fixed effects | β +0.363 [+0.075, +0.650], p(HC3) .014, perm p .0094, n 63 | gate/g2_goroute.txt, g2_goroute_results.csv |
| Go speed from x/y displacement (grid check) | β +0.332 [+0.089, +0.576], p .0084; with FE β +0.349, p .015 | gate/g2_goroute.txt |
| Go speed z-scored within draft year | β +0.349 [+0.092, +0.605], p .0085 | gate/g2_goroute.txt |
| Control sets on a common n of 61 | β 0.30–0.35, p .013–.028 (each of tracked-40 peak, 10-yd split, height, log pick, and all four) | goroute/robustness.csv |
| Drafted only | β +0.387 [+0.108, +0.666], p .0074, n 56 | goroute/robustness.csv |
| Opportunity-neutral outcome | p90 route top speed β +0.293 [+0.102, +0.485], p .0033, n 66; no-catch p90, controlling plays/game: β +0.272, p .011, n 51 | goroute/robustness.csv |
| LOCO prediction (out-of-sample, leave one class out) | SSE reduction 6.6% [−18.5, +29.5]; CI includes 0, so present as weak | goroute/results.txt |
| Provenance (REG audit map) | In the REG-only 195-test map, go-route peak speed is the top positive test: r **0.47 [0.27, 0.64]**, n 68, BH q **.098**, CV ΔR² over forty+weight+position **+0.092 [0.035, 0.159]**. It was selected post hoc from this map. | gate/g3_specificity.txt, signal_map_full_reg.csv |
| Class heterogeneity (must be shown) | 2023 β +0.33 (p .22, n 24); **2024 β +0.075 (p .78, n 24)**; 2025 β +0.64 (p .063, n 15). Without 2025: β +0.25, p .081 | goroute/robustness.csv |

### B. Speed ladder (REG; WRs with all three measures, n 61)
- Means: tracked-40 peak **11.1 yd/s** → Combine go-route peak **10.2** → NFL mean per-game max **8.9**. Source: goroute/fig_speed_ladder.png; recomputed from wr_goroute.parquet.
- *Do not use verdict2's "11.0 / 10.2 / 9.4".*

### C. Signal map (REG)
- 195 drill-measure → game tests can be run on REG. Median partial r **+0.006**. With BH FDR control, **0** tests reach q < .05 and **2** reach q < .10: go-route peak speed (r +0.47) and DB box-drill peak accel (r −0.38). Source: gate/g3_specificity.txt.
- WR route-drill peak acceleration → in-game acceleration is mostly negative: 10 of 13 drills, r from −0.34 to +0.10, most negative POST_CORNER_RIGHT −0.34 [−0.53, −0.12]. Source: gate/g3_specificity.txt.
- Forty tracked peak speed: reliability 0.954; transfer r 0.18 [0.07, 0.30] (REG, n 285); ΔR² over the stopwatch forty −0.001. Source: signal_map_full_reg.csv.

### D. Pre-registered specificity test (passes on REG)
| Claim | Number | Source |
|---|---|---|
| Primary: Fisher-z transfer r ~ game-likeness (GL), 43 drills, peak speed → g_top, weighted least squares (WLS) | slope **+0.061 [0.032, 0.091]**, permutation p **.0065** (10k), Spearman ρ 0.35 (p .022). **Passes** | gate/specificity_reg.json |
| Sensitivity checks | no forty: perm p .0045; 3-part score: p .0034; unweighted ordinary least squares: p .0036 | gate/specificity_reg.json |
| Post hoc leave-outs | without the go route: slope +0.050, perm p .013; without the go route and the forty: slope +0.038 [0.001, 0.075], perm p **.042** | gate/specificity_reg.json |
| Secondary (all 5 measures, 195 rows) | slope +0.019, shared permutation p **.13**. **Not supported across measures.** Say: speed only | gate/specificity_reg.json |
- The original all-games version (perm p .0046; without go + forty p .071) is superseded.

### E. Reliability / R75 (Combine side only, so no game filter is needed; personal repeats verified in gate/g4_attempts.txt)
- Forty peak speed: reliability 0.954, R75 **0.27** reps [0.21, 0.35], n 375. Source: debate/C/reps_needed.csv.
- WR gauntlet peak speed: reliability 0.754, R75 **1.8** [1.1, 3.4], n 93. The two reps are run in opposite directions. Source: debate/C/reps_needed.csv.
- Go-route test-retest: **n 7** only, r 0.85 (95% CI 0.26–0.98). Parallel forms (POST_CORNER_RIGHT + COMEBACK stems): reliability 0.28 [0.16, 0.39], R75 **7.6 [4.6, 15.8]**. Caveat: the 2025 comeback drift. Source: goroute/reliability.csv.
- DB BP45 v0.5 (Combine Drive): two-rep ICC(2,1) 0.21 [0.01, 0.39], R75 **11.4** [4.7, 320] (final/primary/measurement.csv; gate re-bootstrap [4.3, 288]).
  - **Excluding 2024 truncated clips:** ICC 0.15 [−0.15, 0.43], R75 17.6 [4.0, ∞], n 70.
  - Present it as "about 11–18 reps; the upper bound is unbounded".
  - The two reps are mirrored (left and right breaks). They are not identical reps. Source: gate/g1_db.txt.

### F. DB backpedal (weak, secondary; show the failures). REG numbers only.
| Claim | Number | Source |
|---|---|---|
| Link 1, REG: Combine BP45 backpedal speed → game backpedal speed (pos + weight, ≥ 30 transitions) | β +0.198 [+0.006, +0.389], p .043, **n 71**. The all-games version (β 0.226, p .011, n 102) is superseded | gate/g1_db_results.csv |
| … excluding 2024 BP45 reps (= dropping the 2024 class) | β +0.079 [−0.158, +0.317], **p .51**, n 44. **Does not survive** | gate/g1_db_results.csv |
| … class 2024 alone | β +0.45, p .006, n 27. The link rests on the class with truncated clips | gate/g1_db_results.csv |
| Primary, REG: Combine Drive → DRIVE+ (safety + weight, HC3) | β +0.265 [−0.029, +0.558], p(HC3) .077, permutation p .026, n 71 | gate/g1_db_results.csv |
| … excluding 2024 BP45 reps | β +0.229 [−0.091, +0.549], p .16, perm p .057 | gate/g1_db_results.csv |
| DRIVE+ game reliability, REG (split-half, Spearman-Brown) | 0.76 | gate/g1_db.txt |
- Allowed wording: "a weak, same-movement hint in DBs, which does not survive removing the truncated 2024 drill clips".

### G. Football-use facts
- 86.2% of game max speeds come on no-catch routes. Source: debate/D/results_opportunity.txt (REG).
- Go-route speed does not predict the share of routes that are GO routes: r −0.01 [−0.21, +0.23], n 64. Source: debate/D/results.txt (REG).
- Shrunk PSOE leaderboard: 68 WRs ranked; within-player SD 0.47 yd/s; between-player τ 0.20 yd/s; r(Go-Route Speed, PSOE) +0.32 (n 60). Source: goroute/psoe_leaderboard.csv, results.txt (REG).
- Animation pair (equal forty): Trey Palmer (forty 4.33, go 10.97) vs Adonai Mitchell (forty 4.34, go 9.99). Source: goroute/animation_cases.json.

## MUST NOT CLAIM
From verdict2 (still binding):
1. That specificity is proven across all 215/195 pairs or across measures. The secondary test fails (perm p .13). Claim it **for peak speed only**.
2. Forty → in-game launch r −0.59, or any pass-rush τ effect.
3. That Combine Drive measures the break or change of direction, predicts catch-point outcomes, or survives multiplicity (Holm .37–.61).
4. That go-route speed is reliable or well measured (test-retest n 7; parallel forms 0.28), or that it holds in every class (2024 β +0.075, p .78).
5. That PSOE or go-route speed predicts receiving production (YPRR, targets, separation over expected (SOE)): all null.
6. p .0005 (a bootstrap floor). Quote OLS p .011, or permutation p .007.
7. Anything about undrafted players.

New from the gate:

8. **Career snaps.** Do not claim go-route speed → career snaps. It dies with a draft-year/exposure control: β +0.116 [−0.029, +0.261], p .12, perm p .10, n 88; per season p .18 (gate/g5_career.txt). The earlier "+0.22, p .018" lacked a draft-year control. **No production or career claim of any kind.**
   - The chain link "route top speed → snap share" (p < 1e-7) is opportunity-confounded: the opportunity-neutral p90 version turns negative (chain/sensitivity.csv). Do not use it.
9. **DB all-games numbers.** Do not quote any DB number computed on all games (they include PRE/POST). That covers: β 0.22 / perm .023 / n 102, link 1 β 0.226 p .011, the placebo β 0.15–0.19, LOCO +3%, and the DB visuals and leaderboard (`final/visual`, `final/outcome`). Those must be regenerated on REG or dropped.
10. That the DB backpedal link survives the 2024 truncation. It does not (p .51 without 2024).
11. **Signal map.** No "3 tests with q < .05", "q .036" or "7 survive q < .1": on REG, 0 reach q < .05. No "WR gauntlet speed transfers": REG r 0.23 [−0.02, 0.44], q .52. No "route-drill accel r −0.30 to −0.42": use the REG range, which reaches −0.34.
12. Speed ladder "9.4 in games". The REG figure is 8.9.
13. That the raw `attempt` column counts personal reps (it is a station/queue counter), or that BP45 or gauntlet reps are identical repeats (they are mirrored).
14. LOCO prediction "improves out of sample" for the go route as a firm claim. The CI includes 0 (6.6% [−18.5, 29.5]).
15. That the specificity result is independent of the go route and the forty. It weakens to perm p .042 without them.

---

## H. Revision additions (2026-12-12, judge fixes). REG games only.
Scripts: `analysis/final/revise/r1_revise.py` (outputs `r1_revise.txt`, `r1_role.csv`, `r1_pairs.csv`, `r1_case_pair.json`, `r1_outliers.csv`). Every number below is also rebuilt from raw data in `submission/notebook_executed.ipynb` (section 4, "Role controls, football units and the case pair"). HC3 values agree exactly; permutation p values come from separate random streams and can differ in the third decimal, so the writeup quotes HC3 p for these rows.

### H1. Case pair (replaces Palmer vs Mitchell as the opening example)
- Outcome-blind rule: among the 63 model WRs, forties within 0.02 s, weights within 10 lb, same draft class, each ≥ 15 REG games; largest Go-Route Speed gap. Selected: **Brian Thomas Jr.** (2024; forty 4.33; 209 lb; go 10.81; g_top **9.53**, 31 games) vs **Adonai Mitchell** (2024; forty 4.34; 205 lb; go 9.99; g_top **9.23**, 33 games). Forty + weight expect **9.12** for both. Go gap 0.82 yd/s; model-predicted g_top gap **+0.49**; observed **+0.30** yd/s. Source: r1_revise.txt §3, r1_case_pair.json.
- Old pair, for the record: Palmer vs Mitchell g_top gap +0.25 vs model-predicted +0.61 (raw-slope-only +0.58). Do not use Palmer/Mitchell as the hook.
- `players.csv` omits suffixes; display names use "Brian Thomas Jr." and "Marvin Mims Jr." (notebook NAME_FIX).

### H2. Football units and tiebreaker base rate (n 63)
- SD of Go-Route Speed **0.29 yd/s**; 1 SD at fixed forty and weight → **+0.17 yd/s (+0.34 mph)** of mean per-game max speed (raw slope 0.584). Source: r1_revise.txt §1.
- Equal-forty pairs (|Δforty| ≤ 0.02 s): **334** pairs. Go-route gap ≥ 0.5 yd/s in **55 (16%)**; in those, the faster go-route runner has the higher g_top in **80%** (shuffle null 50%, one-sided p **.0014** in r1; notebook value in its section 4; notebook gives the same .0014; quote "p .0014"). All 334 pairs: 65% (p .0018). No equal-forty pair differs by ≥ 1.0 yd/s. Source: r1_pairs.csv.
- Speed-ladder wording: on average the per-game max is **2.2 yd/s** below the tracked-40 peak (11.1 − 8.9; §B). Do not say receivers "never" reach 40 speed.

### H3. Role controls (frozen model + controls; n 63 unless stated)
| Model | β [95% CI] | p(HC3) | n |
|---|---|---|---|
| + slot share (SLOT_WR share of routes) | +0.367 [+0.114, +0.621] | .0053 | 63 |
| + deep-route share (GO/POST/CORNER) | +0.313 [+0.026, +0.601] | .033 | 63 |
| + aDOT (≥ 10 targets) | +0.259 [+0.025, +0.494] | .031 | 54 |
| + slot + deep + aDOT | **+0.328 [+0.111, +0.546]** | **.0039** | 54 |
| Outcome: per-game max on outside routes only | +0.254 [−0.027, +0.535] | .075 | 53 |
| Outcome: per-game max on slot routes only | +0.099 [−0.214, +0.412] | .52 | 39 |
- Must state: the within-alignment estimates are weaker (outside p .075; slot null). Source: r1_role.csv.

### H4. Added-variable outliers
- Five largest negative game residuals (< −0.8 yd/s): Shorter, Green, Felton, Wester, Gould: **5–11 games, ≤ 6 routes per game** (median WR: 20 games, 16.3 routes per game), i.e. limited-snap seasons. Without them: β **+0.292 [+0.052, +0.532], p .018**, n 58. Source: r1_outliers.csv, r1_revise.txt §5. Do not attribute them to injury (not in the data).

### H5. Numbers printed on figures that were not yet in the ledger
- **Fig 5 forest** (goroute/robustness.csv): without class 2023 β +0.413 [+0.007, +0.819], p .047, n 39; without class 2024 β +0.387 [+0.012, +0.762], p .043, n 39; p90 route top | plays/game β +0.318, p .0017, n 66; p90 no-catch routes β +0.203, p .13, n 51; p90 GO routes only β +0.249, p .094, n 58; p90 GO routes | plays/game β +0.296, p .047, n 58; class 2023 β +0.330 [−0.215, +0.876]; class 2025 β +0.642 [−0.042, +1.325]; common-n forty + weight β +0.311, p .015. Plus the H3 role rows.
- **Fig 6 DB per-class rows** (gate/g1_db_results.csv; notebook section 8): class 2023 β +0.11 [−0.24, +0.46], p .53, n 23; class 2025 β +0.20 [−0.32, +0.72], p .45, n 21. **n explanation:** Combine Drive averages BP45 and BP90, so dropping 2024 BP45 clips leaves 2024 DBs scored on BP90 and keeps n 71. Backpedal speed (link 1) uses BP45 only, so the same exclusion drops to n 44.
- **Fig 7 chain** (chain/chain.log, chain/sensitivity.csv; notebook section 9; controls weight only, unlike the frozen model): Go-Route Speed → mean route top speed β +0.459 [+0.274, +0.644], p < .001, n 68; → p90 route top β +0.362 [+0.153, +0.570], p .001, n 60. Route top → YPRR +0.297 [+0.101, +0.494], p .003; | routes/game +0.097, p .52; p90 → YPRR −0.141, p .38; route top → TPRR +0.186, p .098; | routes/game −0.047, p .73; p90 → TPRR −0.236, p .10 (all n 68). Go-Route Speed → YPRR | forty +0.117, p .45; → TPRR | forty −0.020, p .90 (n 56).
- **DRIVE+ game reliability:** 0.76 in the gate (20 random split-halves); the notebook now averages 200 seeded split-halves (value printed in section 8). Treat as "about 0.75". Not quoted in the writeup.
- **Fig 5 title:** 21 of 29 specifications have a 95% CI above 0 (the 29 rows are the H5 robustness rows, the three data-trap checks and the six H3 role rows; the 8 that cross 0 are classes 2023/2024/2025 alone, without 2025, p90 no-catch, p90 GO-only, outside-only and slot-only).
- **Fig 1 title:** the ladder steps 11.1 → 10.2 → 8.9 are drops of 0.9 and 1.3 yd/s (from §B).
- **Fig 4:** partial r +0.32 [+0.11, +0.53], permutation p .0071, slope +0.58 (§A); hollow-dot note from H4.
- **Animation:** the H1 numbers (9.53 / 9.23 over 31 / 33 games; 9.12 expected; gap 0.3 vs predicted 0.5; peaks 10.8 / 9.9 yd/s rounded from 10.81 / 9.99).
- **Table 1:** 45 WRs with a go rep and ≥ 8 games are ranked (of 68 with a PSOE); values from goroute/psoe_leaderboard.csv (identical in the notebook, section 10).

---

## I. Revision 2 additions (2026-12-12, second round of judge fixes). REG games only.
Scripts: `analysis/final/revise/r2_state_dump.py` (pickles the notebook state), `r2_drill_confound.py` (outputs `r2_drill_confound.txt/.json`, `r2_go_reps.csv`), `r2_revise.py` (outputs `r2_revise.txt`, `r2_pairs_top.csv`, `r2_psoe_fe.csv`, `r2_chain.csv`, `r2_chain_gtop.csv`, `r2_spec_components.json`, `r2_anim_plays.json`), `patch_notebook3.py` + `patch_notebook4.py` (notebook changes). Every number below is reproduced exactly in `submission/notebook_executed.ipynb` (sections 4, 7, 9, 10, 11, 12).

### I1. Tiebreaker base rate is not a draft-class artefact (n 63; equal-forty = |Δforty| ≤ 0.02 s)
- Go speed and g_top centred within draft class: go gap ≥ 0.5 in **40** pairs; faster go-route runner plays faster in **85%** (one-sided shuffle p .0002, the floor of 5,000 shuffles; do not quote it as a precise p). All 334 pairs: 64% (p .0048).
- Same-class pairs only (raw): gap ≥ 0.5 in 12 pairs, 75% (p .042); all 105 same-class pairs 59% (p .093).
- Case-pair rule (same class, forty ±0.02 s, weight ±10 lb, ≥ 15 games each): **21** pairs; faster go-route runner plays faster in **9 of 21** (most gaps are small). Top three by go gap (all 2024):
  1. Brian Thomas Jr. vs Adonai Mitchell, picks 23 vs 52: go gap 0.82, predicted +0.49, observed +0.30.
  2. Ricky Pearsall vs Ladd McConkey, picks 31 vs 34: go gap 0.58, predicted +0.31, observed −0.34.
  3. Troy Franklin vs Ladd McConkey, picks 102 vs 34: go gap 0.51, predicted +0.29, observed +0.26.
- Added-variable residuals: Thomas game +0.40 / go +0.44; Mitchell game +0.11 / go −0.38 yd/s (Mitchell sits above the line).

### I2. Football units on a vertical stem
- QB snap-to-throw (`dropback_duration`, on the OL rows) on regular-season plays where a tracked WR's GO route was targeted: median **2.65 s** (n 532); all GO-route plays 2.71 s (n 4,150).
- Held for 2.65 s: 1 SD (+0.17 yd/s) = **0.44 yd**; a 0.5 yd/s go gap (+0.29 yd/s) = **0.77 yd**. Upper bound only (max speed is not held for the whole stem).
- Attenuation (illustration only, not a claim): parallel-forms reliability 0.28 → mean of 2 reps 0.44, of 4 reps 0.61.

### I3. Ball-timing check of the Combine go route (Combine tracking; `r2_drill_confound.txt`, notebook section 4)
- Best reps of the 63 model WRs: peak a median **32 yd** (IQR 29–35) and **4.3 s** after the first step; within the first 25 yd in **2%**.
- BALL is tracked in the go route only in 2025: **29** reps (21 caught = ball within 0.75 yd for ≥ 0.5 s). Release at a median **17.3 yd** (2.8 s); arrival at **44.1 yd** (5.6 s).
- Peak after the release in 100% and before the ball arrives in **100%** of reps, a median **1.6 s** before arrival; the WR then slows a median **1.34 yd/s** by the catch point.
- Peak vs throw: r(peak, release point) **+0.12**; r(peak, arrival time) **−0.05**; caught vs not caught median peak **10.08 vs 10.12** (Mann-Whitney p **.65**).
- Stem-only Go-Route Speed (max speed in the first N yd of the path) in the frozen model (n 63): first 30 yd β **+0.339 [+0.048, +0.630], p(HC3) .023**, perm p .018 (r with full peak 0.94); first 25 yd β **+0.252 [−0.044, +0.548], p .094** (r 0.78); first 20 yd β +0.170, p .19 (r 0.63).
- Must state: shorter stems end before most WRs reach top speed; ball tracking exists for 2025 only.

### I4. PSOE with draft-class fixed effects (replaces the forty + weight expectation in Table 1)
- Class effects on route top speed at fixed forty + weight (vs 2023): 2024 **−0.17 yd/s (p .04)**; 2025 −0.07 (p .40).
- τ **0.19** yd/s (was 0.20); within-player game SD 0.47. Spearman(FE PSOE, old PSOE) over the 45 table WRs **0.94**. Mean PSOE by class: old 2023 +0.07 / 2024 −0.07 / 2025 0.00 → FE +0.01 / 0.00 / −0.01.
- r(Go-Route Speed, FE PSOE) **+0.23** (n 60) (supersedes +0.32 in §G for the leaderboard).
- FE bottom 5: Jaylin Lane (2025) −0.21, Demario Douglas (2023) −0.22, Malik Washington (2024) −0.29 [−0.40, −0.19], Jamari Thrash (2024) −0.35 [−0.50, −0.21], Elic Ayomanor (2025) −0.39. Top 3: Isaac TeSlaa +0.26, Troy Franklin +0.25, Brian Thomas Jr. +0.24 [+0.14, +0.33]. Pearsall moves from 42nd to 37th of 45 (FE PSOE −0.17 [−0.28, −0.05]).

### I5. Chain with the frozen controls (forty + weight; HC3, t-based) — replaces the weight-only Fig 7
- Link 1 = frozen model: β +0.338 [+0.089, +0.586], p .0086, n 63.
- g_top → YPRR: **+0.225 [+0.001, +0.449], p .049**, n 56; + draft slot (log pick, pre-NFL opportunity) **+0.129, p .26**; + routes/game **+0.119, p .47** (may over-control: faster WRs can earn routes).
- g_top → TPRR: +0.044 (p .76); + draft slot −0.084 (p .59); + routes/game −0.144 (p .39).
- Go-Route Speed → YPRR +0.117 (p .45); → TPRR −0.020 (p .90) (n 56).
- r(g_top, routes/game) +0.58; r(log pick, routes/game) −0.49.

### I6. Specificity components (post hoc; 43 drills, WLS, 10,000 permutations)
- (a) speed share alone: slope +0.055 [0.028, 0.081], perm p .0096; without go + forty +0.035, p .055.
- (b) run-up alone: slope **+0.057 [0.026, 0.089], perm p .0048**; without go + forty +0.030, p **.062**.
- r(a, b) across drills +0.74. Present the specificity section as supporting/descriptive, not independent confirmation.

### I7. Figure 5 (compact) and animation
- Fig 5 shows 16 rows: 7 that hold (frozen, FE, x/y, all four controls +0.310 n 61, role +0.328 n 54, p90 +0.293 n 66, stem-30 +0.339) and the 8 of 29 that include 0, plus stem-25. Counts: 21 of 29 robustness specs have CI > 0 (unchanged).
- Animation NFL reps (outcome-blind: GO routes lasting ≥ 6 s with ≤ 5 yd lane drift over 4 s, closest to the player's median GO top speed): Thomas 2024111701/2312 (top 7.99; median of 201 GO routes 8.00); Mitchell 2025120706/3772 (top 8.04; median of 114 GO routes 8.05). On a typical GO route their tops are the same; the season difference is in per-game max speed.

### New MUST NOT CLAIM
16. That the 80% equal-forty concordance is out-of-sample or validated; that the rule's pairs confirm the model (9 of 21; top 3: 2 of 3).
17. That the ball-timing check covers 2023–2024 reps (ball tracked in 2025 only), or that stem speeds under 30 yd carry the effect.
18. That separation gains of 0.44 / 0.77 yd are measured; they are an arithmetic upper bound.
19. That draft slot or routes/game "explains" production causally; only that the raw link does not survive them.

---

## J. Revision 3 additions (2026-12-12, third round of judge fixes). REG games only.
Code: `analysis/final/revise/r3_*_cell.py`, applied to the notebook by `patch_notebook5.py`; every number below is printed by
`submission/notebook_executed.ipynb` (section 10 "Selection" cell; section 11 animation; section 7 Fig 3; section 9 Fig 7).

### J1. Selection into the go-route sample
- Combine WRs 2023–25 in the data (`combine_position == 'WR'`): **107** (2023: 39, 2024: 31, 2025: 37).
- With ≥ 1 GO_ROUTE_RIGHT rep in Combine tracking: **98 (92%)**; with a measured Go-Route Speed: 97.
- Of the 98: **68** have ≥ 5 REG games (the g_top threshold); **63** are in the frozen model (≥ 5 games + forty + weight).
- The 9 without a go rep are all drafted (8 of them have ≥ 5 REG games). Undrafted: 30 of 98 with a go rep (31%) vs 0 of 9 (Fisher exact p .059).
- Drafted only, pick of go-rep vs no-go-rep WRs: median 126 vs 108, Mann-Whitney U 333, **p .67**.
- Among go-rep WRs, model sample vs not: drafted median pick 106 vs 211 (Mann-Whitney p .015); undrafted 7/63 vs 23/35 (Fisher p < .001). The model sample is the earlier-drafted, playing subset (no undrafted claim, per MUST NOT 7).

### J2. Leaderboard and where per-game maxima happen
- r(Go-Route Speed, FE PSOE): **+0.226** over all ranked WRs with a go rep (n 60; = §I4 +0.23); over the 45 table WRs +0.169 (Spearman +0.137).
- Per-game maxima on a route with no catch (REG): **86.2%** of 1,828 WR player-games (confirms §G); frozen-model WRs 87.1% of 1,452; per-player mean 89.0% (median 89.9%, n 82).

### J3. Animation bottom panel (replaces the §I7 "typical GO route" reps)
- Rule (each player's own games): among the plays that set his max speed for their game, GO routes within 4 yd of the starting lane from the snap to the peak; the one whose top is closest to his g_top.
- Thomas: 2024110312/3591, top **9.45** at 3.9 s, 23.9 yd downfield (12 of 31 per-game maxima on GO routes, 4 clean). Mitchell: 2024092905/2695, top **9.13** at 3.6 s, 21.0 yd downfield (11 of 33 on GO routes, 4 clean).
- On screen: g_top 9.53 (+0.40 vs expected 9.12) and 9.23 (+0.11); Combine peaks 10.8 / 10.0 (10.81 / 9.99; Mitchell peaks 6.1 s after his first step, so the Combine window is now 7 s).

### J4. Figure wording
- Fig 3 no longer says "pre-registered"; axis: "Game-likeness score (fixed before testing transfer)". Dashed fit without the forty: slope **+0.063**, perm p **.0045** (= §D "no forty").
- Fig 7 CI for game top speed → YPRR prints as [+0.001, +0.45] (lower bound just above 0).
