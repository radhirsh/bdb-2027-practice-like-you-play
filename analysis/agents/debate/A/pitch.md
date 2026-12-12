# Option A: "Plant & Drive": the Combine backpedal drill sees a DB's break before Sunday

**Metric:** **DRIVE+** = speed 0.5 s after planting out of a backpedal, minus what's expected (yd/s). It is measured in the Combine BACK_PEDAL 45°/90° drills and in every in-game backpedal→break.

## The question
Does the speed a DB reaches in the half-second after his plant at the Combine show up in his breaks on Sundays? If so, does that drive close space at the catch point?

## Evidence (drafted DBs, 2023–25)
1. **The game trait is real.** 30,734 transitions, 115 DBs. DRIVE+ is the residual after coverage, man/zone, throw timing, backpedal speed, turn angle and season (context R² 0.57). Split-half reliability is **0.71–0.76** (n 102). Year-to-year r is 0.44–0.49.
2. **The Combine drill carries it.** Combine v0.5 (45°+90° mean) → game DRIVE+, controls CB/S + weight: **β 0.22 SD/SD [0.01, 0.43], p .039**, permutation p .026, n 102. With Savitzky–Golay smoothing: **β 0.26 [0.08, 0.44], p .006**.
   - It gets *stronger* with forty, log-pick and 10-yd split as controls: **β 0.26, p .011–.019, n 87**. This is information the 40 and the draft board don't hold.
   - In the DB agent's simpler version it survived 17 tests: Holm p .056.
3. **It matters at the catch point.** 663 targeted plays with a transition, where the DB was within 10 yd of a tracked receiver at the throw (93 DBs). Clustered by DB, with controls for separation at the throw, pass length and coverage: **+1 SD drive → 0.42 yd less separation at arrival [0.10, 0.74], p .009** (base 5.9 yd). The slowest-drive quartile arrives at 7.1 yd; the others at 5.2–5.6.
4. **Corners carry it.** CB β 0.32 [0.02, 0.62] (n 56); S 0.15 (n.s.). That fits the football: corners break from the backpedal more often.

## Team use
- **Scouting:** a drill add-on that is independent of the 40 and of draft slot, and that flags corners the 40 undersells. Example: Darrell Luter (pick 155) and Chau Smith-Wade (157) are top-8 in shrunk game DRIVE+ and about 1.2 SD above average on the drill.
- **Coaching:** reliable after about 30 transitions, so it works as an in-season technique KPI by coverage type.

## Figures (7)
1. **Animation:** one DB's Combine rep and a game break, side by side, with synced speed traces. The plant is marked and the 0.5 s drive window is shaded.
2. Measurement schematic: break onset, plant, v0.5.
3. Reliability ladder: Combine (~0.3), game (0.75), forty.
4. Transfer forest plot: control sets, CB/S, draft classes, smoothing variants.
5. Arrival separation by drive quartile.
6. Leaderboard: shrunk DRIVE+ vs Combine drive, with draft pick labelled.
7. Attenuation and power table.

## Weaknesses and how the writeup handles them
- **Combine reliability is only about 0.30.** The two 45° reps break to opposite sides, and the 45° and 90° drills correlate only 0.06. Raw r is 0.17 (bootstrap CI −0.02 to 0.34). We frame this as "the signal survives heavy noise" and recommend more reps.
- **One class drives it.** 2024 β 0.40, 2025 0.23, 2023 −0.04; dropping 2024 gives p .35. We show this in the forest plot.
- **Rank fragility.** Spearman ρ 0.14 (p .16).
- **Forking paths.** v0.5 → DRIVE+ is pre-committed as the primary test; smoothing variants are sensitivity checks.
- **No completion or EPA effect** (p > .35). Player-level catch-point closing has reliability 0.15. We claim distance only.
- **Small spread.** Shrunk player SD is 0.11 yd/s.

## Self-score
- **Football 7:** one role, one moment, the language coaches use, value beyond the 40 and pick, and a catch-point payoff.
- **DS 6:** over-expected baseline, reliability, permutation test, clustered SEs, honest fragility. Marginal p-values cap it.
- **Writeup 7.**
- **Viz 7.5:** the paired drill-to-game animation is distinctive.

## Why B, C and D are weaker
- **B (pass-rush τ):** a crowded lane (40 burst, first step). It uses the 40, not a position drill. Holm p .095. The class signs flip (+0.10/−0.45/−0.09), which is worse instability than ours.
- **C (audit map):** two public notebooks already own this frame. Its results are mostly nulls (median r 0.02) with no player metric for teams to use.
- **D (WR peak speed):** the outcome is game top speed, which teams already know. Gauntlet ΔR² +0.03 (CI crosses 0). The go-route signal's reliability is 0.20. WR speed is the most crowded lane.
