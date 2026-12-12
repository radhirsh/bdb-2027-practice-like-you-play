# Practice Like You Play: The Combine Drill That Looks Most Like a Game Rep Predicts NFL Play Speed Beyond the 40

Trey Palmer and Adonai Mitchell ran the same 40 (4.33 and 4.34), but on the Combine go route Palmer reached 10.97 yd/s and Mitchell 9.99, a gap the stopwatch never saw. Across 63 receivers, each 1 yd/s of go-route speed comes with about 0.58 yd/s more regular-season game top speed, beyond what the 40 and body weight predict.

![Animation: Palmer and Mitchell, Combine go rep and NFL GO route, synced, with a ghost runner at forty-expected speed](figures/anim_goroute.gif)

*Animation. Top: each player's fastest Combine go-route rep, path and speed trace. Bottom: a representative regular-season GO route, the one whose top speed is closest to his median. The hollow ghost runs his path at the pace his forty and weight predict, rescaled to the same per-play units. On a single play both stay level with their ghosts: the go-route signal is a season average, not a single snap. Data: NFL Big Data Bowl 2027.*

**The question.** Does a Combine drill that looks like a game rep tell a team something about in-game speed that the 40 does not? For wide receivers, we found one such drill: the go route. We measure it with two metrics:
- **Go-Route Speed**: peak speed on the Combine go route.
- **PSOE (Play Speed over Expected)**: a receiver's in-game route top speed minus what his forty and weight predict.

## Why the 40 isn't game speed

The 40 is a track event: a set start, a straight line, no ball and no defender. A route is a sprint that starts from a stance, builds over a long stem and has to stay ready to break. Sensor tracking shows that these are different speeds (Figure 1). For the 61 WRs with all three measures, the average peak was:
- **11.1 yd/s** on the tracked 40;
- **10.2 yd/s** on the Combine go route;
- **8.9 yd/s** in a regular-season game (mean of per-game max).

![Speed ladder: tracked 40, Combine go route, NFL games](figures/fig1_speed_ladder.png)

*Figure 1. Receivers never reach their 40 speed in games. Mean peak speed for 61 WRs: 11.1 yd/s on the tracked 40, 10.2 on the Combine go route, 8.9 as the mean per-game max in regular-season games. Data: NFL Big Data Bowl 2027.*

The 40 is extremely repeatable: the two tracked reps agree at reliability 0.954. But a measure can repeat well and still say little about games. Tracked 40 peak speed relates to in-game top speed at only r 0.18 [0.07, 0.30] (n 285). It adds nothing over the stopwatch time (ΔR² −0.001).

We ran every drill measure against its game analogue: 195 tests on regular-season games, adjusting for position and weight (Figure 2). The median partial r was +0.006. With false-discovery-rate control, none reached q < .05. Two reached q < .10:
- **WR go-route peak speed:** r +0.47.
- **DB box-drill peak acceleration:** r −0.38, a negative link.

Route-drill acceleration mostly ran the wrong way. In 10 of 13 WR route drills, peak acceleration related negatively to in-game acceleration (r from −0.34 to +0.10). High peak acceleration in a scripted cut drill did not mark a fast accelerator in games.

![Signal map of 195 drill-to-game tests](figures/fig2_signal_map.png)

*Figure 2. Almost no Combine drill measure transfers to its game analogue. Each dot is one drill measure (x: partial r with the matching regular-season game measure, adjusted for position and weight; rows: the five measures; dot size: players). Median r +0.006 across 195 tests. Labelled: the go route (r +0.47, the top positive test) and the negative route-drill acceleration pairs (as low as −0.34). Data: NFL Big Data Bowl 2027.*

## One drill travels

The go route is the Combine drill most like a game rep: a long, straight vertical stem run at near-full speed. We froze one model before testing it. In-game top speed (each receiver's mean per-game max, regular season only) is regressed on go-route speed, the forty and weight, all standardised, with robust (HC3) standard errors.

- **Go-route speed, standardised β:** **+0.338 [+0.089, +0.586]**.
- **p-values:** OLS .011; HC3 .0086; Freedman-Lane permutation .0071.
- **Partial r:** +0.32 (bootstrap [0.11, 0.53]).
- **Raw units:** +0.58 yd/s game top speed per 1 yd/s go-route speed.
- **Sample:** 63 WRs (2023: 24, 2024: 24, 2025: 15).

![Added-variable plot](figures/fig4_added_variable.png)

*Figure 4. Go-route speed predicts game speed after the forty and weight are taken out. Both axes are residuals from forty + weight (yd/s); each dot is one of 63 WRs, with Palmer and Mitchell labelled. Raw slope 0.58 yd/s per yd/s, partial r +0.32 [0.11, 0.53]; standardised β +0.338 [+0.089, +0.586], permutation p .0071. Data: NFL Big Data Bowl 2027.*

We tested whether the result is fragile (Figure 5).

**Draft class.** Adding draft-year fixed effects gives β +0.363 [+0.075, +0.650], p .014.

**Field grid.** The 2025 class has a different x/y grid. Recomputing go speed from x/y displacement gives β +0.332 [+0.089, +0.576], p .0084. Z-scoring within draft year gives β +0.349 [+0.092, +0.605], p .0085. Go-route speed does not differ by year (Kruskal-Wallis p .15).

**Other speed controls.** On a common sample of 61, adding any of these keeps β at 0.30–0.35 (p .013–.028):
- tracked-40 peak speed;
- 10-yard split;
- height;
- draft pick;
- all four at once.

Drafted players only: β +0.387 [+0.108, +0.666], p .0074, n 56.

**It is the player, not the play-calling.** 86.2% of game max speeds come on routes without a catch, so this is not after-the-catch speed. Go-route speed does not predict how often a receiver runs GO routes (r −0.01 [−0.21, +0.23]). An opportunity-neutral outcome, the 90th-percentile route top speed, gives β +0.293 [+0.102, +0.485], p .0033, n 66. On routes without a catch, with plays per game controlled, it gives β +0.272, p .011, n 51.

**What does not hold up.**
- The effect is not in every class. 2023: β +0.33, p .22. **2024: β +0.075, p .78.** 2025: β +0.64, p .063.
- Without the 2025 class, p is .081.
- Prediction for a held-out draft class is weak: squared error drops by 6.6% [−18.5, +29.5], and that interval includes zero.
- We picked the go route after seeing the signal map, where its q was .098. Read the p-values with that selection in mind.

![Robustness forest](figures/fig5_robustness_forest.png)

*Figure 5. The go-route effect holds across controls and outcome definitions, but not in every draft class. Each row is the standardised β with 95% CI under one variation: frozen primary, draft-year fixed effects, grid checks, added speed controls, drafted only, opportunity-neutral outcomes and each class alone. The 2024 class sits near zero. Data: NFL Big Data Bowl 2027.*

## Is it the drill being game-like?

If the go route works because it looks like a game rep, then other game-like drills should also transfer better. Before looking at any transfer results, we wrote down a **game-likeness score** from Combine tracking alone. It averages two parts:
- how close the drill's peak gets to the player's own 40 peak;
- how far the player runs in a straight line before he reaches that peak.

The pre-registered test regresses each drill's speed transfer (peak speed vs game top speed, 43 drills) on its game-likeness score.

**It passes for top speed.** Slope +0.061 [0.032, 0.091], permutation p .0065, Spearman ρ 0.35 (p .022). It also passes all three pre-set sensitivity checks:
- dropping the 40: p .0045;
- a three-part score: p .0034;
- unweighted regression: p .0036.

Two limits apply.

**The go route and the forty carry part of the result.** Removing the go route afterwards leaves p .013. Removing both gives slope +0.038 [0.001, 0.075], p .042.

**It holds for top speed only.** The secondary test across all five measures (top speed, two early-sprint velocities, acceleration and deceleration) fails: slope +0.019, permutation p .13. Specificity is a supported rule for top speed, and only a description for the other measures.

![Specificity test](figures/fig3_specificity.png)

*Figure 3. For top speed, more game-like drills transfer more (pre-registered; slope +0.061 [0.032, 0.091], permutation p .0065). Each point is one of 43 drills: x is the game-likeness score, y is the partial r between drill peak speed and game top speed, with 95% CI. The go route is highlighted. The test fails across measures (p .13). Data: NFL Big Data Bowl 2027.*

## Where the chain breaks

Teams care about catches, not speed, so we followed the chain past speed. It breaks at the next link:
- Neither go-route speed nor PSOE predicts yards per route run, targets per route run or separation over expected. All are null.
- In-game route top speed relates to yards per route run only through opportunity: receivers who run more routes get more chances to hit a high max. Controlling routes per game, or using the opportunity-neutral 90th-percentile speed, removes the link.
- Go-route speed does not predict career snaps once draft year and exposure are controlled: β +0.116 [−0.029, +0.261], p .12.

So this is **not** a production metric. What the go route measures is how fast a receiver actually plays: the speed he brings to the field, which the defense has to respect on every snap. Production depends on more than that: quarterback, scheme, targets, hands. Teams should combine Go-Route Speed and PSOE with their own route-running and target-earning evaluations rather than expect speed alone to show up in the box score.

![Chain figure](figures/fig7_chain.png)

*Figure 7. The chain from Combine drill to production breaks after game speed. Blue: Go-Route Speed → route top speed (mean and 90th percentile) holds. Orange: the raw route top speed → yards per route link, driven by opportunity. Hollow (CI includes zero): the same link controlling routes per game or using 90th-percentile speed, every targets-per-route link, and Go-Route Speed → yards or targets per route given the forty. Standardised β with 95% CI. Data: NFL Big Data Bowl 2027.*

## A cautionary example: the DB backpedal

> **Data trap.** The same idea seemed to work for defensive backs. A Combine backpedal-and-transition drill (BP45) appeared to predict in-game backpedal speed: β +0.198 [+0.006, +0.389], p .043, n 71, regular season. It does not survive a data check. The 2024 BP45 clips are truncated: the median clip is 5.9 s in 2024, against 11.5 s in 2023 and 10.0 s in 2025. Without the 2024 reps, β is +0.079 [−0.158, +0.317], p .51, n 44. The 2024 class alone gives β +0.45, p .006. The whole link rests on the class with cut-off clips. Our summary drill score (Combine Drive) against an in-game backpedal composite (DRIVE+) gives β +0.265 [−0.029, +0.558], p .077, n 71. Without 2024 it gives p .16. **At most a weak, same-movement hint in DBs, and it does not survive removing the truncated 2024 clips.** We first ran this pipeline on all games, and about 21% of transitions were preseason or postseason. Checking clip lengths and filtering to the regular season changed the conclusion.

![DB panel](figures/fig6_db_panel.png)

*Figure 6. The DB backpedal link disappears without the truncated 2024 clips. Left: median BP45 clip length by year (2024 is about half as long). Right: β with 95% CI for backpedal speed → game backpedal speed, for all classes (+0.198), each class alone (2024 only: +0.45) and without the 2024 clips (+0.079, p .51); below, Combine Drive → DRIVE+ with and without 2024 (p .077 and .16). Regular season only. Data: NFL Big Data Bowl 2027.*

## How to use it

**1. Scouting tiebreaker.** When two receivers run the same 40, check Go-Route Speed. Palmer and Mitchell were 0.01 s apart in the 40 and about 1 yd/s apart on the go route. Use it to break ties, not to rank a board. It rests on 63 players, it does not appear in the 2024 class, and one rep is a noisy measure.

**2. Combine protocol: get more reps and log them properly.** Reps-to-trust (**R75**) is the number of reps whose average reaches reliability 0.75. It differs a lot by drill:

- **Forty, peak speed:** reliability 0.954 for one rep; R75 0.27 [0.21, 0.35].
- **WR gauntlet, peak speed:** 0.754; R75 1.8 [1.1, 3.4].
- **Go route (parallel forms):** 0.28; R75 7.6 [4.6, 15.8].
- **DB BP45 (Combine Drive):** 0.21; R75 about 11–18 reps, upper bound unbounded.

- One 40 rep is enough; one go route is not. Only seven WRs ran it twice. Those seven agreed at r 0.85, but the CI runs from 0.26 to 0.98.
- Run the go route at least twice, in both directions.
- Log **direction and a personal rep number**. The raw `attempt` field is a station queue counter. The gauntlet and BP45 reps are mirrored (one each way), not identical repeats.
- Check clip length before analysis. The 2024 BP45 clips are truncated.

**3. In season: PSOE.** For each receiver, take in-game route top speed, subtract what his forty and weight predict, and shrink the result toward zero by his sample size. Players differ by a true spread of about 0.20 yd/s, while one player varies by 0.47 yd/s from game to game. That is why the shrinkage matters. PSOE tracks Go-Route Speed (r +0.32, n 60). Use it to flag receivers who play faster or slower than their testing, for example after an injury or a change of role.

![PSOE leaderboard](figures/table1_psoe_leaderboard.png)

*Table 1. Shrunk PSOE leaderboard, top 10 and bottom 5 receivers with a Combine go rep and enough regular-season games: PSOE with 80% interval, class, Go-Route Speed, forty, pick and games. Rank order within overlapping intervals is not meaningful. Data: NFL Big Data Bowl 2027.*

## Limitations

- **Small sample.** 63 receivers in three classes. The 2024 class shows no effect (p .78), and dropping 2025 leaves p .081.
- **Selected after seeing the data.** The go route came out of a 195-test map (q .098), and the frozen test is not corrected for that.
- **Weak out-of-sample.** Held-out-class prediction: 6.6% [−18.5, +29.5].
- **Measurement.** Go-route reliability is poorly identified: only seven pairs, and the parallel forms reach 0.28. Those forms use the comeback stem, which ends about 10 yards deeper in 2025.
- **Outcome.** The outcome is in-game play speed, not production. No link to receiving production or career snaps survives.
- **Scope.** Specificity is supported for top speed only. The DB example fails a data check. The official 40 cannot be matched to a tracked rep, so we use both the stopwatch time and the tracked peak.

---

## Appendix

**Data.** NFL Big Data Bowl 2027: Combine tracking at 10 Hz (2023–2025 classes) and NFL tracking. Every game measure uses regular-season games only (`season_type == 'REG'`). Reps are numbered per player by time, not by the raw `attempt` field.

**Definitions.**
- **Go-Route Speed:** peak speed on the player's fastest GO_ROUTE_RIGHT rep.
- **Game top speed:** the mean over regular-season games of the player's max route speed.
- **PSOE:** route top speed minus the forty + weight prediction, empirical-Bayes shrunk.
- **Game-likeness score:** mean of z(drill peak / own tracked-40 peak) and z(straight-line distance before peak), computed across 43 drills.
- **R75:** the reps needed for reliability 0.75 (Spearman-Brown), with a bootstrap CI.

**Methods.**
- Frozen primary: OLS with HC3 standard errors and a Freedman-Lane permutation test (10,000 permutations).
- Specificity: weighted least squares on Fisher-z transfer r, pre-registered, with a 10,000-permutation test.
- Signal map: Benjamini-Hochberg false-discovery rate.
- Held-out prediction: leave one draft class out.

**Links.** Kaggle notebook: [attached public notebook]. Code: `goroute.py`, `g1`–`g5` gate scripts. Pre-registration: `preregistration.md` (written before any transfer statistic was computed).
