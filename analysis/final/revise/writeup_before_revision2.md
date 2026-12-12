# Practice Like You Play: The Combine Drill That Looks Most Like a Game Rep Predicts NFL Play Speed Beyond the 40

Brian Thomas Jr. and Adonai Mitchell came out of the 2024 class with the same 40 (4.33 and 4.34) and nearly the same weight (209 and 205 lb). A forty-and-weight model expects the same regular-season game speed from both: 9.12 yd/s. On the Combine go route, Thomas reached 10.81 yd/s and Mitchell 9.99. Over 31 and 33 games, Thomas's mean per-game max speed was 9.53 and Mitchell's 9.23. The gap is 0.30 yd/s, smaller than the 0.49 our model predicts but in the same direction, and it comes from 2024, the class where the effect is weakest. We chose the pair by a rule that never looks at game speed: same class, forties within 0.02 s, weights within 10 lb, at least 15 games each, largest go-route gap.

![Animation: Thomas and Mitchell, Combine go rep on top, each regular-season game's max speed below](figures/anim_goroute.gif)

*Animation. Top: each player's Combine go rep, with a ghost at the speed his forty and weight predict. Bottom: one dot per regular-season game; dashed line = forty-and-weight prediction; bar = season mean.*

**The question.** Does the Combine drill that looks most like a game rep tell a team something about game speed that the 40 does not? For wide receivers, one drill does: the go route. We built two metrics:
- **Go-Route Speed**: peak speed on the Combine go route.
- **PSOE (Play Speed over Expected)**: in-game route top speed minus what forty and weight predict.

**How we got here, in order.** We first tested every drill against games and picked the go route from that map. We then froze one model for it and stress-tested it. Last, we wrote a game-likeness score and pre-registered a test of whether game-like drills transfer more. That test was written knowing the forty and the go route transfer well. Read every p-value with that sequence in mind.

## Why the 40 isn't game speed

The 40 is a track event: a set start, a straight line, no ball, no defender. A route starts from a stance, builds over a long stem and has to stay ready to break.

![Speed ladder](figures/fig1_speed_ladder.png)

*Figure 1. Mean peak speed for 61 WRs: 11.1 yd/s on the tracked 40, 10.2 on the go route, 8.9 as the mean regular-season per-game max, 2.2 yd/s below the 40 peak on average.*

The 40 repeats almost perfectly (reliability 0.954), yet tracked 40 peak speed relates to in-game top speed at only r 0.18 [0.07, 0.30] (n 285) and adds nothing over the stopwatch time (ΔR² −0.001).

## Almost nothing transfers, and one drill does

We ran every drill measure against its game analogue: 195 tests on regular-season games, adjusted for position and weight. The median partial r was +0.006. Under false-discovery control none reached q < .05; two reached q < .10: WR go-route peak speed (r +0.47) and DB box-drill acceleration (r −0.38). In 10 of 13 WR route drills, peak acceleration related negatively to game acceleration (as low as −0.34).

![Signal map of 195 drill-to-game tests](figures/fig2_signal_map.png)

*Figure 2. Each dot is one drill measure's transfer to its game analogue; only the go route stands clear of zero.*

**Is it because the drill looks like a game rep?** Our pre-registered game-likeness score averages two Combine-only parts: how close the drill's peak gets to the player's own 40 peak, and how far he runs straight before reaching it. Across 43 drills, game-likeness predicts top-speed transfer: slope +0.061 [0.032, 0.091], permutation p .0065, Spearman ρ 0.35. All three pre-set sensitivity checks pass (p .0034–.0045). Two limits: the go route and the forty carry part of it (without both, p .042), and it holds for top speed only (all five measures: p .13).

![Specificity test](figures/fig3_specificity.png)

*Figure 3. More game-like drills transfer more top speed (pre-registered; 43 drills, 95% CIs).*

## The go route, tested hard

The frozen model regresses in-game top speed (mean per-game max, regular season) on go-route speed, forty and weight, all standardised, with HC3 errors:
- **β +0.338 [+0.089, +0.586]**; p OLS .011, HC3 .0086, Freedman-Lane permutation .0071; partial r +0.32 [0.11, 0.53].
- **Raw units:** +0.58 yd/s of game speed per 1 yd/s of go-route speed.
- **Sample:** 63 WRs (2023: 24, 2024: 24, 2025: 15).

![Added-variable plot](figures/fig4_added_variable.png)

*Figure 4. Both axes are residuals from forty and weight. Hollow dots are five WRs with 5–11 games and at most 6 routes per game; without them β is +0.292, p .018.*

**In football units.** Go-Route Speed has an SD of 0.29 yd/s. At the same forty and weight, 1 SD more is worth +0.17 yd/s (+0.34 mph) of per-game max speed. In 334 pairs of WRs whose forties are within 0.02 s, the go-route gap is at least 0.5 yd/s in 16%, and in those pairs the faster go-route runner plays faster in 80% (shuffle null 50%, p .0014).

**Robustness (Figure 5).**
- **Draft class and grid:** draft-year fixed effects, β +0.363 [+0.075, +0.650], p .014. Go speed rebuilt from x/y displacement, β +0.332, p .0084; z-scored within year, β +0.349, p .0085.
- **Other controls:** tracked-40 peak, 10-yard split, height, draft pick or all four keep β at 0.30–0.35 (n 61). Drafted only: β +0.387, p .0074.
- **Role:** slot share, deep-route share (GO/POST/CORNER) and aDOT together leave β at +0.328 [+0.111, +0.546], p .0039 (n 54).
- **Player, not play-calling:** 86.2% of game max speeds come on routes without a catch, and go-route speed does not predict GO-route share (r −0.01). The opportunity-neutral 90th-percentile route speed gives β +0.293, p .0033.

**What does not hold up.**
- 2024 class alone: β +0.075, p .78. Without 2025: p .081.
- On outside routes alone, β is +0.254, p .075; on slot routes alone it is null.
- Held-out-class prediction: squared error −6.6% [−18.5, +29.5], an interval that includes zero.

![Robustness forest](figures/fig5_robustness_forest.png)

*Figure 5. The effect holds across controls and outcome definitions but not within every draft class.*

## A data trap: the DB backpedal

> A Combine backpedal drill (BP45) seemed to predict in-game backpedal speed: β +0.198, p .043, n 71. But the 2024 clips are truncated (median 5.9 s vs 11.5 s in 2023 and 10.0 s in 2025). Without 2024 reps, β is +0.079, p .51 (n 44); 2024 alone gives β +0.45. The link rests on the cut-off clips. Our first run also mixed in preseason and postseason games (about 21% of transitions). Check clip lengths and season type before modelling.

![DB panel](figures/fig6_db_panel.png)

*Figure 6. Left: 2024 BP45 clips are about half as long. Right: the backpedal link vanishes without them.*

## Where the chain breaks

Teams want production, so we followed the chain. Go-route speed and PSOE predict neither yards per route run, targets per route run nor separation over expected. Route top speed relates to yards per route only through opportunity: controlling routes per game, or using the 90th-percentile speed, removes the link. Go-route speed does not predict career snaps once draft year is controlled (β +0.116, p .12). This is **not** a production metric. It measures how fast a receiver actually plays, the speed a defense has to respect on every snap.

![Chain figure](figures/fig7_chain.png)

*Figure 7. Go-Route Speed reaches game speed; the production links do not survive opportunity controls.*

## How to use it

**1. Scouting tiebreaker.** When two receivers run the same 40, check Go-Route Speed. A gap of 0.5 yd/s or more shows up in about one equal-forty pair in six, and the faster go-route runner plays faster about four times in five. Use it to break ties, not to rank a board.

**2. Combine protocol.** Reps-to-trust (**R75**) is the number of reps whose average reaches reliability 0.75:
- forty, peak speed: R75 0.27 [0.21, 0.35]; WR gauntlet: 1.8 [1.1, 3.4];
- go route (parallel forms, reliability 0.28): 7.6 [4.6, 15.8]; DB BP45: about 11–18, upper bound unbounded.

One 40 rep is enough; one go route is not. Only seven WRs ran it twice (r 0.85, CI 0.26–0.98). Run it at least twice, log direction and a personal rep number (the raw `attempt` field is a station counter), and check clip length.

**3. In season: PSOE.** Take in-game route top speed, subtract the forty-and-weight prediction and shrink toward zero by sample size. True player spread is about 0.20 yd/s against 0.47 yd/s of game-to-game noise, so shrinkage matters. PSOE tracks Go-Route Speed (r +0.32, n 60). A receiver who drops below his testing, such as Pearsall or Washington at the bottom of Table 1, is a prompt to check injury and role, not a verdict.

![PSOE leaderboard](figures/table1_psoe_leaderboard.png)

*Table 1. Shrunk PSOE with 80% intervals for WRs with a go rep and at least 8 games; 68 WRs have a PSOE in total.*

## Limitations

- **Selection and size.** The go route was picked from a 195-test map (q .098) and rests on 63 receivers; the 2024 class shows no effect.
- **Measurement.** Go-route reliability is poorly identified: seven test-retest pairs; parallel forms use a comeback stem that ends about 10 yards deeper in 2025.
- **Role.** Scheme and quarterback are not modelled, and the outside-only estimate is not significant.
- **Scope.** The outcome is play speed, not production. Specificity holds for top speed only. The official 40 cannot be matched to a tracked rep.

**Data and code.** NFL Big Data Bowl 2027; regular-season games only. Every number, definition and figure is rebuilt from the raw data in the public notebook: [Kaggle notebook](KAGGLE_NOTEBOOK_URL).
