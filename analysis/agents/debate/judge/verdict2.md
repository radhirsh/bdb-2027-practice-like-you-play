# Judge verdict 2 (supersedes verdict.md)

**Spot-checks of the new facts**
- **Correction to fact 4.** The drill's backpedal speed adds nothing once Combine Drive is in the model (β −0.008, p .97). Combine Drive's β is unchanged (0.23); collinearity (r 0.82) only widens its CI. Honest read: backpedal and break cannot be separated. The placebo still fails: in-game backpedal speed β 0.15–0.19, p .02. A as a "break" metric is dead.
- **"Forty → launch r −0.59" is not supported.** In B's rusher table the raw r is −0.80, confounded by weight. Within weight + position: β −0.24, p .065.
- **The 215-pair map is not a matched-vs-mismatched design.** Every row pairs a drill measure with the *same* generic game measure (peak speed → g_top, acc → g_acc …). Coding movement match now, after seeing results, is circular.
- **The only Combine-tracking result that survives FDR and adds over the 40 is WR go-route peak speed:** r 0.51, q .036, ΔR² +0.09 [0.01, 0.14].

## Decision
**Accept "specificity" as the frame, but not as a 215-pair law. The hero is the one result that survives: WR go-route speed**. DB drive is a second, weaker same-movement example, presented with its failures. B is out. R75 is the protocol payoff.

**Title:** *Practice Like You Play: Only the Combine Drill That Looks Like a Game Rep Predicts Game Speed*

**Metrics:**
- **Go-Route Speed** (Combine).
- **PSOE**: Play Speed over Expected = in-game route top speed minus the forty+weight prediction.
- **R75**: reps needed for reliability 0.75.

## Arc
1. **The 40 is a track event.** WR top speed: 11.0 yd/s in the 40, 10.2 in the go route, 9.4 in games.
2. **215 drill→game tests, median r 0.02.** Route-drill acceleration runs *backwards* (r −0.30 to −0.42).
3. **The go route transfers.** Partial r +0.32 [0.10, 0.52] beyond forty+weight (OLS p .011). CV ΔR² +0.079; holds with tracked-40 peak, 10-yd split, pick.
4. **It is the player, not the targets.** 86% of game max speeds come on no-catch routes. Go-route speed doesn't predict GO share (r −0.01).
5. **It shows up in careers.** Go-route speed → career offensive snaps +0.22 [0.04, 0.38], p .018; the forty is n.s. (pending analysis 3).
6. **The same lesson, weaker, for DBs.** Combine Drive → DRIVE+ β 0.22 (perm p .023), but Holm .37–.61, LOCO +3% [−18, 15], and the catch-point link is null.
7. **Rep budget.** WR gauntlet R75 1.8; DB drive R75 11 [4.7, 320]. Run vertical routes twice; log direction.

## Figures (8) + animation
- **Animation:** a WR's Combine go rep and NFL GO route, synced, with a ghost at forty-expected speed (analysis 5).
1. Speed ladder: 40 → go route → game (D results.txt).
2. Signal map: 215 tests, reliability × r, go route and accel negatives labelled (signal_map_full.csv).
3. Specificity test: peak-speed transfer vs drill game-likeness (needs analysis 1).
4. Added-variable plot: go-route vs game speed (D).
5. Robustness forest: definitions, opportunity-neutral, classes, LOCO prediction (needs analysis 2).
6. DB panel: fig_forest plus fig_o4_discriminant_forest (existing).
7. R75 rep budget (C/reps_needed.csv + final/primary/measurement.csv).
8. **Table:** shrunk PSOE leaderboard with Go-Route Speed, forty, pick and snaps (needs analysis 5).

## Analyses still needed (most important first)
1. **Pre-registered, objective specificity test.**
   - Blind to transfer, compute per-drill game-likeness: drill peak as a share of own tracked-40 peak, and straight-line distance before the peak.
   - Regress Fisher-z transfer r on it (measure fixed effects, n-weights); permute drill labels within measure (10k).
   - Report it even if null; if null, section 3 becomes descriptive.
2. **Freeze go-route primary.** z(g_top) ~ z(go) + z(forty) + z(weight), HC3, with a permutation p. Add LOCO prediction with bootstrap CI, controls on a common n. State provenance (q .036 of 215; 2024 r 0.07).
3. **Production link done properly.** Career snaps and per-season snap share, controlling forty, weight, pick **and draft year/exposure**. Report the production nulls beside it.
4. **Reliability bound.** Only 7 WRs ran two go reps (r 0.85). Build parallel forms from the straight-stem top speed of the post-corner and comeback drills. Report reliability, disattenuated r, R75 with CI.
5. **Leaderboard and case plays.** Empirical-Bayes PSOE with 80% intervals. Pick two equal-40 WRs with divergent go-route speed for the animation.

## Claims we must NOT make
- That specificity is proven across 215 pairs (unless analysis 1 passes).
- That the forty predicts in-game launch at r −0.59, or any pass-rush τ effect.
- That Combine Drive measures the break or change of direction, predicts catch-point outcomes, or survives multiplicity.
- That go-route speed is reliable (not measurable), or that it holds in every class (2024 r 0.07).
- That PSOE or go-route speed predicts receiving production (all null). Snaps only.
- p .0005 (bootstrap floor). Quote OLS p .011.
- Anything about undrafted players.
