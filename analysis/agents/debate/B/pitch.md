# Option B: "The Forty Has Two Numbers": Rise Time (τ) for pass rushers

**Metric:** **Rise Time (τ)**, in seconds to reach 63% of own top speed in the tracked 40. Lower is better.

## Question
Two rushers both run 4.65. Does *how* they got there (fast start then plateau, or a slow build) predict rookie QB pressure?

## Evidence (n = 80 rushers, 50+ rush reps, QC-passed tracked 40)
1. **Clean fit.** v(t)=vmax(1−e^(−t/τ)) fits 782 attempts by 418 players: median R² 0.995, RMSE 0.18 m/s. vmax essentially is the stopwatch (r −0.97 with forty). τ is new: r −0.11 with forty, and 99% of its variance is left after forty+weight+position. Reliability 0.65.
2. **τ predicts pressure rate beyond forty+weight+position.** b −0.33 SD/SD [−0.54, −0.12], p .002, Holm .095 across 48 tests. Holds with log pick (−0.31, p .005), with get-off (−0.31, p .006), with Spearman (−0.31) and after dropping 5 influential points (−0.36, p .0002). Leave-one-class-out improves all 3 classes.
3. **Over expected (new).** Adjusted for blitz, dropback time and alignment: −0.33, p .002. Adding the leave-self-out teammates' pressure rate (same team and season) changes nothing: −0.34 [−0.56, −0.12], p .003, and the teammates' rate has b −0.03. **But** a full team-season fixed effect gives −0.16 (p .27). That fixed effect absorbs the rookie's own pressures, so I read it as over-control. A judge may not.
4. **Sacks over expected:** −0.22 [−0.49, +0.04], p .10 (base rate 1.0%, underpowered).

## Team use
- **Scouting:** τ is free from existing 40 tape and breaks ties between rushers with the same forty and weight. A "two-number forty" card shows vmax and τ, with τ shrunk toward the position mean.
- **Combine protocol:** time both attempts; τ needs two runs.

## Figures (6)
1. Two velocity curves with the same forty and different τ (the hook).
2. vmax×τ scatter of 418 players; τ is orthogonal to the forty.
3. Partial-residual plot of pressure against τ, with named rushers.
4. Forest plot of τ across specs, classes, edge/interior and leave-one-class-out.
5. Leaderboard of shrunken τ next to rookie pressure rate.
6. **Animation:** two 40s side by side with v(t) drawing live and the τ point flashing.

## Weaknesses (honest)
- **No in-game mechanism; this is fatal for the "acceleration" title.** τ does not predict in-game launch on 43,207 pass-rush reps:

  | In-game measure | b | p |
  |---|---|---|
  | Get-off | +0.07 | .45 |
  | Speed 1.0 s after own get-off | −0.03 | .75 |
  | Peak acceleration in the first 1.5 s | +0.02 | .87 |
  | In-game rise time | −0.11 | .45 |

  These game measures are very reliable (split-half 0.98), and launch speed does predict pressure over expected (+0.43, p .0003). The Combine τ simply does not capture it. The honest claim is "sprint *shape* carries signal the forty hides; mechanism unknown."
- **Fragile subgroups.** Edge −0.36 (p .07) and interior −0.26 (p .07). The class splits are mixed (+0.10, −0.45, −0.09). The effect weakens at 150+ rushes (−0.27, p .04). Holm .095.
- **Players who skip the 40 cannot be scored.** τ from DL drill starts is noise: pass-rush drill test-retest r 0.17, r with 40-τ 0.09.
- **Crowded topic.** The only way to stand apart is to show that the 10-yard split and drill first-step tracking add nothing (dline.py), and that only the physics decomposition does.

## Self-score
- **Football 5.** Clear question, but no mechanism and a fragile team control.
- **DS 6.** Good physics model and validation, but a marginal effect after multiplicity.
- **Writeup 7.** One crisp idea.
- **Viz 7.** Strong curve animation.

## Why the others are weaker
- **A (DB plant-and-drive):** the Combine post-plant measure has reliability 0.28–0.34, so single-player scores are mostly noise. Holm .056 across 17 tests is no stronger than B.
- **C (audit map):** a median transfer r of 0.02 makes it a negative-results paper with no player tool, in the crowded "reliability" lane.
- **D (WR peak speed):** go-route proxy reliability is 0.20 at n 71, and the gauntlet ΔR² CI crosses 0. The outcome is game top speed, not production.

**Bottom line:** B's headline survives most controls but fails the mechanism test. A shows the *same movement* transferring from Combine to game, so A is now the more defensible lead. B fits best as a supporting section ("the forty hides a second number").
