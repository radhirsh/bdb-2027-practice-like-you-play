# Figure captions and alt text

All figures and the animation are written by the companion notebook (`submission/notebook.ipynb`, executed copy `notebook_executed.ipynb`) from the raw competition data. The scripts in `src/` are an earlier version and are superseded. Every number comes from `analysis/final/gate/claims_ledger.md` (regular-season games only). Source on every figure: "Data: NFL Big Data Bowl 2027".

Counted toward the <10 limit: 7 figures + 1 table + 1 animation = 9. `anim_goroute_keyframe.png` is a static fallback for the GIF (its last frame), not a separate visual.

## anim_goroute.gif
**Caption:** Top: each player's Combine go rep, with a ghost at the speed his forty and weight predict. Bottom: one dot per regular-season game; dashed line = forty-and-weight prediction; bar = season mean.
**Alt text:** Two receivers with the same forty, Brian Thomas Jr. (blue) and Adonai Mitchell (orange). In the top panel both run their Combine go route; Thomas finishes ahead of his hollow ghost at a peak of 10.8 yd/s, Mitchell behind his at 9.9. In the bottom panel dots for each regular-season game appear one by one. Both share a dashed prediction line at 9.12 yd/s; Thomas's season mean settles at 9.53 and Mitchell's at 9.23.

## fig1_speed_ladder.png
**Caption:** Mean peak speed for 61 WRs: 11.1 yd/s on the tracked 40, 10.2 on the go route, 8.9 as the mean regular-season per-game max, 2.2 yd/s below the 40 peak on average.
**Alt text:** Slope chart with three columns (tracked 40, Combine go route, NFL games). Grey lines for 61 receivers all slope down; a black mean line goes 11.1, 10.2, 8.9. Thomas (blue) and Mitchell (orange) start together at the 40; Thomas stays higher on the go route and in games.

## fig2_signal_map.png
**Caption:** Each dot is one drill measure's transfer to its game analogue; only the go route stands clear of zero.
**Alt text:** Dot strip chart with five rows of movement measures; x is the partial correlation with the matching game measure. Grey dots cluster around zero. A blue dot for the WR go route sits far right at +0.47 in the peak-speed row. In the acceleration row, orange dots for 13 WR route drills are mostly below zero (post-corner labelled −0.34) and a ringed dot for the DB box drill is labelled −0.38.

## fig3_specificity.png
**Caption:** More game-like drills transfer more top speed (pre-registered; 43 drills, 95% CIs).
**Alt text:** Scatter plot of 43 drills: x is the game-likeness score, y is the top-speed transfer correlation with interval bars. An orange fit line rises. Short shuttle and 3-cone sit low on the left; the forty and the WR go route (blue) sit high on the right.

## fig4_added_variable.png
**Caption:** Both axes are residuals from forty and weight. Hollow dots are five WRs with 5–11 games and at most 6 routes per game; without them β is +0.292, p .018.
**Alt text:** Scatter plot of 63 receivers with a rising black line. Thomas (large blue dot, right, above the line) and Mitchell (large orange dot, left) are labelled with leader lines. Five hollow dots at the bottom are low-usage receivers.

## fig5_robustness_forest.png
**Caption:** The effect holds across controls and outcome definitions but not within every draft class.
**Alt text:** Forest plot of 29 estimates in six groups. Most sit between 0.26 and 0.41 with intervals above zero. Orange rows whose intervals cross zero: each draft class alone (2024 near zero), without 2025, two p90 variants, and the outside-only and slot-only outcomes.

## fig6_db_panel.png
**Caption:** Left: 2024 BP45 clips are about half as long. Right: the backpedal link vanishes without them.
**Alt text:** Left: clip lengths by class; 2023 and 2025 cluster near 10–12 s, 2024 (orange) near 6 s. Right: forest plot; the all-class backpedal link (+0.20) is driven by the 2024 class alone (+0.45, orange); excluding 2024 clips gives +0.08 with an interval across zero. Combine Drive rows also cross zero.

## fig7_chain.png
**Caption:** Go-Route Speed reaches game speed; the production links do not survive opportunity controls.
**Alt text:** Forest plot of ten links. Two blue rows (go-route speed to game route speed) sit clearly above zero. One orange row (route top speed to yards per route) is positive but disappears when routes per game are controlled; all other rows are hollow with intervals across zero.

## table1_psoe_leaderboard.png
**Caption:** Shrunk PSOE with 80% intervals for WRs with a go rep and at least 8 games; 68 WRs have a PSOE in total.
**Alt text:** Table of the top 10 and bottom 5 of 45 ranked receivers with PSOE, 80% interval, class, Go-Route Speed, forty, pick and games. Brian Thomas Jr. (rank 7) is in bold.
