# Option D: "Route Speed Is Play Speed"
**Metric: PSOE (Play Speed over Expected)** = a WR's in-game route top speed minus what his 40 and weight predict. The Combine predictor is **Go-Route Speed**: his tracked top speed in the GO_ROUTE_RIGHT drill.

## The question
Two WRs run the same 40. Does their Combine go-route speed (a 56-yd release while tracking a ball) tell you who plays faster on Sundays?

## Evidence (WRs, 2023–25 regular season; controls forty + weight; bootstrap 95% CI)
1. **A different effort from the 40.** 98 WRs, 56.3 yd run. Top speed comes at 31.6 yd and averages 10.16 yd/s, against 11+ in the tracked 40. It correlates only 0.45 with 40 peak speed.
2. **It transfers beyond the 40.** Partial r +0.32 [0.10, 0.52], p .0005, n 63. Spearman +0.35. CV ΔR² +0.079 (range over 50 fold splits: 0.025–0.135). It holds with:
   - tracked-40 peak, 10-yd split, height or pick added: +0.32
   - 5 speed definitions: +0.31 to +0.33
   - 5 influential points dropped: +0.37
   - a Huber robust fit: p .011
3. **Not an opportunity artefact.** 86% of each WR's per-game max speed comes on routes without a catch. Go-Route Speed does not predict how often a WR runs GO routes in games (r −0.01). It holds on per-route speed:
   - p90 across all routes: +0.34 [0.12, 0.53], controlling plays per game
   - no-catch routes, p90 (reliability 0.95): +0.32 [0.08, 0.51]
   - GO routes only, p90: +0.31 [0.03, 0.56]
4. **Game speed is a trait.** Season reliability 0.96; GO-route speed split-half 0.91.
5. **Performance link.** Go-Route Speed predicts career offensive snaps beyond forty, weight and pick: +0.22 [0.04, 0.38], p .018, n 88. The forty doesn't (+0.13, p .13).

## Team use
- **Scouting:** the tiebreaker between two 4.45 WRs. It separates "track speed" from "plays faster than timed".
- **Pro personnel:** a PSOE leaderboard: Tucker +0.65, T. Johnson +0.56, Franklin +0.54 yd/s.

## Figures
1. Two equal-40 WRs with different go-route speed curves.
2. Added-variable scatter: Go-Route Speed vs game speed, forty and weight partialled out.
3. Robustness forest plot.
4. "Where the max happens" bar.
5. Speed ladder per player: 40 (11.0) → go route (10.2) → game (9.4).
6. PSOE leaderboard with shrinkage intervals.
7. **Animation:** the same WR's Combine go rep and his NFL GO route in sync, with a "ghost" moving at the speed his 40 predicts.

## Weaknesses
- **Winner's curse.** The drill was picked from 215 audit tests (q .054). By draft class r is 0.31 / 0.07 / 0.60; leaving 2025 out gives +0.24, p .053. Handling: leave-one-class-out, the full 13-drill panel, shrinkage.
- **Reliability not measurable.** Only 7 two-rep WRs (r 0.85). Cross-drill proxies are weak: post-corner 0.34, gauntlet 0.13.
- **Thin production link.** PSOE does not predict:
   - vertical separation over expected (+0.26, p .14, Spearman 0.01)
   - deep target rate, yards per route run, or YAC over expected

  The one link is snaps, and PSOE→snaps (0.46) is partly mechanical.
- **Small n:** 63–88 WRs, drafted players only.

## Self-score
- **Football 6:** native and scout-legible, but faster doesn't yet turn into production.
- **DS 7:** clean over-expected metric, strong robustness and confound checks; selection and reliability are soft.
- **Writeup 7:** short, memorable story.
- **Viz 8:** the paired Combine-and-game animation stands out.

## Why the others are weaker
- **A (DB plant-and-drive):** the Combine measure is unreliable (0.28–0.34). β 0.25 misses Holm (.056), and the "drive" half (closing speed) doesn't transfer.
- **B (pass-rush τ):** Holm .095 over 48 tests, opposite sign in 2023, n 80. It's also in the most crowded lane (acceleration and first step).
- **C (audit map):** its headline is a null (median r 0.02). It sits in the crowded reliability lane, and an inventory isn't a usable metric. D is C's best finding, told as a story.
