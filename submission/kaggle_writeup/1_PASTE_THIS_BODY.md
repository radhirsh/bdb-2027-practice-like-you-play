Two receivers run the same 40. Which one plays faster on Sundays? The 40 can't say. The Combine **go route**, a 40-plus-yard vertical with a stance, a stem and a ball, can. For 63 receivers from the 2023–2025 classes, at the same forty and weight, a faster go route goes with faster regular-season play: **β +0.338 [+0.089, +0.586], permutation p .0071**.

Brian Thomas Jr. and Adonai Mitchell (2024) ran near-identical forties. Thomas ran the go route 0.82 yd/s faster. The model predicted he would play 0.49 yd/s faster per game, and he played 0.30 yd/s faster.

This is a strong lead, not a validated tool. It is in-sample, it was picked from 195 drill-to-game tests, it is null in the 2024 class, and it does not yet improve out-of-sample prediction. We show all of that below.


>>>>> INSERT IMAGE 1: upload "01_anim_goroute.gif" here (delete this line) <<<<<


*Animation. Top: each player's fastest Combine go rep, from x/y tracking. Bottom: the regular-season GO route on which he hit his typical per-game max, from the snap. Right: every game's max speed; Thomas averages 9.53 and Mitchell 9.23, against 9.12 expected from forty and weight. Hollow ghost: the same path at forty-expected speed.*

## What we claim, and how strong it is

We define two metrics:
- **Go-Route Speed**: peak speed on the Combine go route.
- **PSOE (Play Speed over Expected)**: in-game route top speed minus what forty, weight and draft class predict.

The frozen model regresses regular-season game top speed (the mean of each game's max) on Go-Route Speed, forty and weight. **β +0.338 [+0.089, +0.586], permutation p .0071, n 63 WRs.**

This is an in-sample signal, and it is **not yet validated out of sample**:
- When we predict each draft class from the other two, the gain is +6.6%, with a 95% CI of −18.5% to +29.5%.
- We picked the go route after testing every drill (195 tests). Its q of .098 is not significant at .05.
- The 2024 class alone shows no effect (β +0.075).

## Why the 40 isn't game speed

The 40 is a track event: a set start, a straight line, no ball. A route starts from a stance and builds over a long stem.


>>>>> INSERT IMAGE 2: upload "02_fig1_speed_ladder.png" here (delete this line) <<<<<


*Figure 1. Mean peak speed for 61 WRs: 11.1 yd/s on the tracked 40, 10.2 on the go route, 8.9 as the mean regular-season per-game max.*

The 40 repeats almost perfectly (reliability 0.954). Yet its tracked peak speed relates to in-game top speed at only r 0.18, and it adds nothing over the stopwatch time.

## Almost nothing transfers, and one drill does

We tested every drill measure against its in-game analogue on regular-season games, adjusting for position and weight: 195 tests. The median partial r was +0.006. None reached q < .05. Two reached q < .10: WR go-route peak speed (r +0.47) and DB box-drill acceleration (r −0.38). In 10 of 13 WR route drills, peak acceleration related *negatively* to game acceleration.


>>>>> INSERT IMAGE 3: upload "03_fig2_signal_map.png" here (delete this line) <<<<<


*Figure 2. Each dot is one drill measure's transfer to its game analogue. The forty is ringed for reference. Only the go route stands clear of zero.*


>>>>> INSERT IMAGE 4: upload "04_fig4_added_variable.png" here (delete this line) <<<<<


*Figure 4. Both axes are residuals from forty and weight. Hollow dots are five WRs with 5–11 games and at most 6 routes per game; without them β is +0.292, p .018.*

The effect holds when we add draft-year fixed effects, rebuild go speed from x/y, add role controls (slot share, deep-route share, aDOT) or switch to an opportunity-neutral outcome. Of 29 robustness specifications, **8 include zero**: each single class, the sample without 2025, the no-catch and GO-only p90 outcomes, and the outside-only and slot-only outcomes (Figure 5).


>>>>> INSERT IMAGE 5: upload "05_fig5_robustness_forest.png" here (delete this line) <<<<<


*Figure 5. Standardised β of Go-Route Speed with 95% HC3 CIs across 29 specifications. 21 of 29 exclude zero. Orange: the 8 that include zero (single classes, without 2025, no-catch and GO-only p90, slot- and outside-only), plus the 25-yd stem side check.*

## Is it the ball?

The Combine go route is a thrown-ball drill. A receiver who throttles down to track a short throw would post a lower peak.
- **Timing.** The peak comes a median 32 yd and 4.3 s after the first step. In 2025, the only class with ball tracking (29 reps), every peak comes after the release and a median 1.6 s before the ball arrives. Receivers slow down to catch only after the peak.
- **No link to the throw.** Peak speed barely moves with the release point (r +0.12) or with arrival time (r −0.05). Caught and uncaught reps peak alike (10.08 vs 10.12 yd/s, p .65).
- **Stem only.** Rebuilt from the first 30 yd of the rep, β is +0.339 (p .023). Over the first 25 yd it is +0.25 (p .09), but only 2% of receivers have peaked by then.

## Do game-like drills transfer more? (supporting, descriptive)

We scored every drill on game-likeness, using Combine data only. The score has two parts: how close the drill's peak gets to the player's own 40 peak, and how far he runs straight before reaching it. We wrote this test down *after* the map had pointed to the go route, so it is not independent confirmation.

Across 43 drills, more game-like drills transfer more top speed: slope +0.061 [0.032, 0.091], permutation p .0065. Part one sits close to the outcome, so we also tested the run-up part alone: it gives p .0048. Both weaken without the go route and the forty (score p .042, run-up alone p .062), and the drills share players. It holds for top speed only (all five measures: p .13).

The forty scores as the *most* game-like drill on this scale. That is not a contradiction: it reaches top speed after the longest straight run-up. The scale rewards building to full speed in a straight line, which the 40 and the go route share. What the 40 lacks is the stance, the stem and the ball, and that is where the go route adds information.


>>>>> INSERT IMAGE 6: upload "06_fig3_specificity.png" here (delete this line) <<<<<


*Figure 3. Each dot is one drill; the slope is in Fisher-z units of partial r per SD of game-likeness. Bars are 95% bootstrap CIs.*

## In football terms

- **Size.** At the same forty and weight, one SD of Go-Route Speed (0.29 yd/s) is worth +0.17 yd/s (0.34 mph) of per-game max speed. Game-to-game noise is 0.47 yd/s.
- **Why top speed.** 86% of a receiver's per-game maxima come on routes where he does not catch the ball. Top speed is the threat that moves safeties on every snap, not only on targets.
- **On a vertical stem.** On targeted GO routes, the median snap-to-throw time is 2.65 s. If the edge held for that whole stem, 1 SD would add at most 0.4 yd of separation, and a 0.5 yd/s go-route gap about 0.8 yd. That is an upper bound.
- **On the board.** Among 334 pairs of WRs whose forties are within 0.02 s, the faster go-route runner played faster 65% of the time, and 80% when the go-route gap was at least 0.5 yd/s (55 pairs, about one in six). Pairs reuse the same 63 players, so this restates the regression; it is not separate evidence.
- **One rep is noisy.** Go-route reliability is 0.28 (parallel forms). Under a stricter pairing rule (same class, weights within 10 lb, 15+ games), the faster go-route runner played faster in only 9 of 21 pairs. On today's single rep, use it only for large gaps. The fix is more reps (see the protocol below).

## A data trap: the DB backpedal

> A Combine backpedal drill (BP45) seemed to predict in-game backpedal speed: β +0.198, p .043, n 71. But the 2024 clips are truncated (median 5.9 s, against 11.5 s in 2023 and 10.0 s in 2025). Without the 2024 reps, β is +0.079 (p .51, n 44); 2024 alone gives +0.45. The link rests on cut-off clips. Our first pass also mixed in preseason and postseason games (about 21% of transitions). **Check clip lengths and season type before modelling.**


>>>>> INSERT IMAGE 7: upload "07_fig6_db_panel.png" here (delete this line) <<<<<


*Figure 6. Left: 2024 BP45 clips are about half as long. Right: the backpedal link disappears without them.*

## Where the chain breaks

Teams want production, so we followed the chain with the frozen controls. Game top speed relates to yards per route run (β +0.225, p .049, n 56), but the link disappears with draft slot, which is fixed before the season (+0.129, p .26). It also disappears with routes per game (+0.119, p .47), which may over-control. Game speed does not predict targets per route. Go-Route Speed predicts neither directly, and it does not predict career snaps once draft year is controlled (p .12). This is **not** a production metric. It measures how fast a receiver actually plays.


>>>>> INSERT IMAGE 8: upload "08_fig7_chain.png" here (delete this line) <<<<<


*Figure 7. Link 1 (blue) is the frozen model. The raw speed–yards link (orange) does not survive draft slot.*

## How to use it

**1. Scouting tiebreaker.** When two receivers run the same 40 and their go routes differ by 0.5 yd/s or more, lean toward the faster go route. Do not rank a board with it.

**2. Combine protocol.** Reps-to-trust (**R75**) is the number of reps whose average reaches reliability 0.75. One 40 rep is enough (R75 0.27). The WR gauntlet needs about two (1.8). The go route needs about eight (7.6 [4.6, 15.8]), and only seven WRs ran it twice. Two reps would lift reliability only to about 0.44, and four to about 0.61. Eight full go routes are not realistic at a Combine. A practical target is three or four, timed on tracking, plus the tracked 40 as an anchor. Log a personal rep number (the raw `attempt` field is a station counter) and check clip lengths.

**3. In season: PSOE.** Take in-game route top speed and subtract the forty-weight-class prediction. Then shrink toward zero by sample size, because true spread (0.19 yd/s) is small against game-to-game noise. The class term matters: at the same forty and weight, the 2024 class ran 0.17 yd/s slower (p .04). Adding it leaves the order nearly unchanged (Spearman 0.94), and the bottom five now spread across all three classes. A low PSOE, like Malik Washington's or Jamari Thrash's, is a prompt to check role and health, not a verdict.


>>>>> INSERT IMAGE 9: upload "09_table1_psoe_leaderboard.png" here (delete this line) <<<<<


*Table 1. PSOE (expectation from forty, weight and draft class; shrunk) with 80% intervals, top 10 and bottom 5 of the 45 WRs with a go rep and at least 8 games. PSOE is a game-side measure for in-season use; it tracks Go-Route Speed only loosely (r +0.23). † fewer than 15 games.*

## Limitations

- **Selection and validation.** The go route was picked from a 195-test map (q .098), rests on 63 receivers, is null in 2024 and has no out-of-sample gain yet.
- **Selection.** 98 of 107 Combine WRs (92%) ran the go route, and running it is unrelated to draft pick (p .67). The model sample is the 63 of them with 5+ regular-season games, a forty and a weight, so it is the earlier-drafted subset that got playing time (median pick 106 vs 211).
- **Measurement.** Go-route reliability is poorly identified: seven test-retest pairs, and the parallel forms use a comeback stem that ends about 10 yd deeper in 2025.
- **Opportunity.** A per-game maximum rises with routes run. The p90 route top speed holds (+0.29, p .003), as does no-catch p90 with plays per game controlled (+0.27, p .011). The no-catch and GO-only p90 without that control include zero.
- **Role.** Scheme and quarterback are not modelled, and the outside-only estimate is not significant.
- **Scope.** The outcome is play speed, not production. Game-likeness holds for top speed only. The official 40 cannot be matched to a tracked rep.

**Data and code.** NFL Big Data Bowl 2027; regular-season games only. The public notebook rebuilds every number, definition and figure from the raw data: [Kaggle notebook](https://www.kaggle.com/code/sridharsukumar/practice-like-you-play-bdb-2027).
