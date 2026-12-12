# Figure captions and alt text

All figures and the animation are written by the companion notebook (`submission/notebook.ipynb`, executed copy `notebook_executed.ipynb`) from the raw competition data. The scripts in `src/` are an earlier version and are superseded. Every number comes from `analysis/final/gate/claims_ledger.md` (regular-season games only). Source on every figure: "Data: NFL Big Data Bowl 2027".

Counted toward the <10 limit: 7 figures + 1 table + 1 animation = 9. `anim_goroute_keyframe.png` is a static fallback for the GIF (its last frame), not a separate visual. The writeup uses no markdown tables (the three case pairs are a list).

## anim_goroute.gif
**Caption:** Top: each player's fastest Combine go rep, drawn from x/y tracking. Bottom: for each player, the regular-season GO route on which he reached a season-typical per-game max (of the plays that set his max speed in a game, the clean vertical GO route closest to his season mean), drawn as yards downfield from the snap. Right: every regular-season game's max speed; bars = season game speed, dashed line = forty + weight expectation. Hollow ghost: the same path at the speed his forty and weight predict.
**Alt text:** Two field panels and a dot strip. In the top panel Brian Thomas Jr. (blue, pick 23) and Adonai Mitchell (orange, pick 52), both 4.33–4.34 forties, run their Combine go routes; Thomas pulls ahead of his hollow ghost and peaks at 10.8 yd/s, Mitchell stays behind his and peaks at 10.0. In the bottom panel each runs the GO route on which he hit his typical game max: Thomas peaks at 9.5 yd/s about 24 yards downfield, ahead of his ghost; Mitchell peaks at 9.1, level with his. On the right, dots show each player's max speed in every game (31 and 33 games); Thomas's mean is 9.53 (+0.40 over the 9.12 his forty and weight predict), Mitchell's 9.23 (+0.11).

## fig1_speed_ladder.png
**Caption:** Mean peak speed for 61 WRs: 11.1 yd/s on the tracked 40, 10.2 on the go route, 8.9 as the mean regular-season per-game max.
**Alt text:** Slope chart with three columns (tracked 40, Combine go route, NFL games). Grey lines for 61 receivers all slope down; a black mean line goes 11.1, 10.2, 8.9. Thomas (blue) and Mitchell (orange) start together at the 40; Thomas stays higher on the go route and in games.

## fig2_signal_map.png
**Caption:** Each dot is one drill measure's transfer to its game analogue. The forty is ringed for reference. Only the go route stands clear of zero.
**Alt text:** Dot strip chart with five rows of movement measures; x is the partial correlation with the matching game measure. Grey dots cluster around zero. In the peak-speed row a ringed dot for the forty sits at +0.18 and a blue dot for the WR go route sits far right at +0.47. In the acceleration row, orange dots for 13 WR route drills are mostly below zero (post-corner labelled −0.34) and a ringed dot for the DB box drill is labelled −0.38.

## fig3_specificity.png
**Caption:** Each dot is one drill; the slope is in Fisher-z units of partial r per SD of the game-likeness score (fixed before testing transfer). The dashed line refits without the forty (slope +0.063, permutation p .0045). Bars are 95% bootstrap CIs.
**Alt text:** Scatter plot of 43 drills: x is the game-likeness score, y is the top-speed transfer correlation with interval bars. An orange fit line rises; a dashed black refit without the forty lies almost on top of it. Shuttle and 3-cone sit low on the left; the WR go route (blue) sits high on the right, and a note explains that the forty is at the top of the score because it reaches top speed after the longest straight run-up. The footer notes the result weakens without the go route and the forty.

## fig4_added_variable.png
**Caption:** Both axes are residuals from forty and weight. Hollow dots are five WRs with 5–11 games and at most 6 routes per game; without them β is +0.292, p .018.
**Alt text:** Scatter plot of 63 receivers with a rising black line. Thomas (large blue dot, right, above the line) and Mitchell (large orange dot, left, slightly above the line) are labelled. Five hollow dots at the bottom are low-usage receivers.

## fig5_robustness_forest.png
**Caption:** Standardised β of Go-Route Speed (95% CI, HC3). Holds: frozen primary +0.34; draft-year fixed effects +0.36; go speed from x/y +0.33; tracked-40 peak, 10-yd split, height and pick added +0.31 (n 61); slot share, deep share and aDOT added +0.33 (n 54); p90 route top speed +0.29 (n 66); stem only, first 30 yd, +0.34. Includes zero (orange): classes 2023 (+0.33), 2024 (+0.08) and 2025 (+0.64) alone; without 2025 (+0.25); p90 on no-catch routes (+0.20); p90 on GO routes only (+0.25); outside routes only (+0.25); slot routes only (+0.10); stem only, first 25 yd (+0.25).
**Alt text:** Forest plot of 16 estimates. The top seven (blue frozen primary, then grey) sit between 0.29 and 0.36 with intervals above zero. Below a gap, nine orange rows have intervals crossing zero: each draft class alone (2024 near zero), without 2025, two p90 variants, outside-only, slot-only and the 25-yard stem.

## fig6_db_panel.png
**Caption:** Left: 2024 BP45 clips are about half as long. Right: the backpedal link disappears without them.
**Alt text:** Left: clip lengths by class; 2023 and 2025 cluster near 10–12 s, 2024 (orange) near 6 s. Right: forest plot; the all-class backpedal link (+0.20) is driven by the 2024 class alone (+0.45, orange); excluding 2024 clips gives +0.08 with an interval across zero. Combine Drive rows also cross zero.

## fig7_chain.png
**Caption:** Link 1 (blue) is the frozen model. The raw speed–yards link (orange; 95% CI lower bound +0.001, just above 0) does not survive draft slot.
**Alt text:** Forest plot of nine links, all controlling forty and weight, with beta, 95% CI, p and n printed on the right. The blue top row (Go-Route Speed to game top speed, +0.34 [+0.09, +0.59], n 63) sits above zero. The orange row (game top speed to yards per route, +0.22 [+0.001, +0.45]) barely clears zero; adding draft slot or routes per game pulls it to about +0.12 with intervals across zero. Targets-per-route rows and the direct Go-Route Speed rows are hollow, centred near zero.

## table1_psoe_leaderboard.png
**Caption:** PSOE (expectation from forty, weight and draft class; shrunk) with 80% intervals, Go-Route Speed (yd/s) and regular-season games. Shows the top 10 and bottom 5 of the 45 WRs with a go rep and at least 8 games. † fewer than 15 games; interval wider.
**Alt text:** Table of the top 10 and bottom 5 of 45 ranked receivers with PSOE, 80% interval, class, Go-Route Speed, forty, pick and games. Isaac TeSlaa (+0.26, 11 games, marked with a dagger) leads; Brian Thomas Jr. (rank 3) is in bold. Seven of the 15 rows carry a dagger for fewer than 15 games. The bottom five, from Jaylin Lane (−0.21) to Elic Ayomanor (−0.39), come from all three classes.
