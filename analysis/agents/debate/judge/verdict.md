# Judge verdict: BDB 2027 thesis

**Spot-checks**
- **A:** a2_transfer.csv confirms β 0.22 [0.01, 0.43], perm p .026, classes −0.04/0.40/0.23. a4 confirms −0.42 yd. *Discrepancy:* "stronger with forty/pick" is a sample effect. On the same n 87 with no forty control, my re-run gives β 0.26. Combine Drive vs forty r 0.03.
- **B:** pressure_oe ~ τ is **−0.16, p .27**, not −0.33 at p .002. Subgroups are EDGE −0.28 (p .34) and ≥150 rushes +0.01. LODO gain is 2–4%, not 13%.
- **C:** confirmed (R75 median 6.15; 13/81; 8/31; gauntlet 1.83).
- **D:** r +0.32 confirmed. But p .0005 is the bootstrap floor (OLS p .011). The same-movement GO/no-catch results need the plays-per-game control (without it: p .08/.13).

## 1. Scores (weights 30/30/20/20)
| | Football | DS | Write | Viz | Wtd |
|---|---|---|---|---|---|
| **A** | 7.5: one role, one moment, same movement, open lane | 6: real over-expected metric (rel 0.71–0.76); marginal p, one class carries it | 7.5 | 8: paired drill/game animation | **7.2** |
| **B** | 4: no mechanism, crowded | 4: over-expected effect null in own file | 6 | 7 | 5.0 |
| **C** | 5.5: protocol, not player tool; crowded lane | 7: rigorous CIs | 6: reads as nulls | 6.5 | 6.3 |
| **D** | 5.5: top speed already known; crowded; no production | 6.5: robust, but winner's curse | 7 | 8 | 6.6 |

## 2. Decision
**A leads. C's R75 is the honest measurement layer. D's go-route is a single replication panel. B is dropped.**

**Title:** *Plant & Drive: The Combine Backpedal Drill Sees a Corner's Break, Faintly*

**Metrics:**
- **DRIVE+**: game speed 0.5 s after the plant, over expected (yd/s).
- **Combine Drive**: drill v0.5.
- **R75**: reps needed to reach reliability 0.75.

## 3. Arc
1. **Two corners, one forty.** Combine Drive is independent of the 40 (r 0.03); the forty does not predict DRIVE+ (β 0.09, p .44).
2. **DRIVE+ is a game trait.** 30,734 transitions, 115 DBs, context R² 0.57, split-half 0.71–0.76.
3. **The drill sees it.** Primary β 0.22 [0.01, 0.43], perm p .026, n 102. CB 0.32; S n.s.
4. **Why faintly.** Combine reliability 0.30, R75 ≈ 14 reps; disattenuated β from #3.
5. **Does it matter Sunday?** Separation at arrival vs leave-one-out DRIVE+ (#1); currently 0.42 yd per SD at play level.
6. **Transfer needs the same movement.** Median r 0.02 across 215 tests. Matched pairs survive (DB drive; WR go-route r 0.32); mismatched ones flip (route accel r −0.30 to −0.42).
7. **Use.** A scouting flag (Luter #155, Smith-Wade #157); 4+ reps per side; an in-season KPI.

## 4. Figures (7 + 1 table) and animation
- **Animation:** one CB's Combine rep and a game break, synced speed traces, plant marked, 0.5 s window shaded (#5).
1. Measurement schematic (from the a2 transition detection).
2. DRIVE+ reliability vs number of transitions (#5).
3. Added-variable scatter, Combine Drive vs DRIVE+, by CB/S (a2_players.parquet).
4. Transfer forest plot: primary, perm, controls on a common n, CB/S, classes, LOCO; smoothing as sensitivity only (a2_transfer.csv + #2).
5. R75 ladder: forty peak 0.27, WR gauntlet 1.8, DB-45 v05 ~14, game DRIVE+ (C/reps_needed.csv).
6. Separation at arrival vs leave-one-out DRIVE+ (#1).
7. Same-movement signal map (audit signal_map_full.csv).
8. **Table:** shrunk DRIVE+ leaderboard with Combine Drive and pick (a5 + #5).

## 5. Analyses to run before writing
1. **Out-of-sample catch-point link.** For the 663 targeted plays, use the DB's EB-shrunk DRIVE+ from *other games* only. Fit a mixed model of separation at arrival on it, controlling separation at the throw, air yards, coverage and route, with a DB random intercept and game-clustered SEs. Also fit the reduced form from Combine Drive. Report the completion and EPA nulls. If the result is null, reword section 5.
2. **Freeze and validate the primary.** c_v05 (45°+90° mean, raw z) → doe05, with safety + weight controls and HC1 SE. Report one p, plus Holm across the 17-test family. Run leave-one-class-out *prediction* with CI. Fit every control set on a common n.
3. **Measurement.** Split the 45° reps by break side. Report consistency vs absolute ICC and R75 with a bootstrap CI. Give the bootstrapped disattenuated β and the Spearman-Brown projected β at 4 and 6 reps.
4. **Discriminant validity.** Control for 3-cone, shuttle and drill top speed. Placebos: Combine Drive → game DB top speed and backpedal speed, expected ≈0.
5. **Reliability curve, shrinkage and case plays.** Split-half DRIVE+ at 10–150 transitions, EB intervals, and the leaderboard. Pick 2 same-40 CBs with high and low Combine Drive, verified for the animation.

## 6. Claims we must NOT make
- That it predicts completions, EPA, or coverage production (p > .35).
- That it is "stronger with forty/pick controls" (a sample artefact), or that it "survives multiple testing" (Holm .056).
- That it is consistent across classes. 2023 is −0.04; dropping 2024 gives p .35.
- That Combine Drive ranks individual prospects (reliability 0.30, ρ 0.14).
- That the smoothing p .006 is the headline, or that the play-level 0.42 yd is causal or a Combine effect.
- Anything about safeties or undrafted players.
- Pass-rush τ "over expected" or any mechanism.
- That go-route speed drives WR production; quote D at OLS p .011, selected from 215 tests.
