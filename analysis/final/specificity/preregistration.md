# Pre-registration: objective specificity test (verdict2, analysis 1)

Written 2026-12-12 before any transfer statistic was computed or looked at in this analysis.
Before writing this, I looked only at the drill list, the measure-to-game pairings and `n_transfer`
in `signal_map_full.csv`. I did not look at `transfer_r`, its CI or p. Nothing below changes after the results are in.

## Hypothesis
Drills that look more like game movement (an open-field sprint at near-full speed after a long build-up)
transfer more strongly to the matching game measure. This is the specificity hypothesis.

## Units
The 43 drills in `analysis/agents/audit/signal_map_full.csv`, each with at least 40 players.
Transfer r = `transfer_r`, the partial r between the player's mean drill measure (within-drill z)
and the game analogue, adjusting for position and weight. `n_transfer` ranges from 31 to 346, so every row is used.

## Game-likeness score (Combine tracking only; no game data)
Per attempt, I reuse exactly the moving window from `combine_measures.py`: smoothed speed s3 is a centred
3-frame mean, the window runs over frames with s3 > 0.5 yd/s, attempts must have at least 11 frames, and attempts
with any s3 > 12.5 are dropped. Positions use centred 3-frame mean x and y.
- **Player's tracked-40 peak** P40 = the player's maximum `peak_speed` over all his FORTY_YARD_DASH attempts.
- **(a) speed share** = attempt peak s3 / P40. The drill value is the median over attempts by players who have a P40.
- **(b) run-up distance** = straight-line distance (yd) from the position at movement start to the position
  at the frame of peak s3. The drill value is the median over all kept attempts.
- (c) time above 60% (secondary only) = share of window frames with s3 > 0.6·P40. The drill value is the median.

**Primary score GL = mean( z(a), z(b) )**, with each z taken across the 43 drills. Higher means more game-like.
A drill with fewer than 15 attempts that have a P40 gets no (a), so GL = z(b) alone. I expect this not to happen.

## Models
Fisher z = atanh(transfer_r), with weights w = n_transfer − 3.
1. **Primary**: rows where peak_speed pairs with g_top (43 drills). Weighted least squares: z ~ 1 + GL.
2. **Secondary**: all 5 paired measures (peak_speed/g_top, v05/g_v05, v10/g_v10, peak_acc/g_acc,
   peak_dec/g_dec; 215 rows). Weighted least squares: z ~ GL + measure fixed effects. The CI uses
   cluster-robust standard errors by drill.

## Tests
- Permutation test, 10,000 permutations, seed 2027, two-sided on the GL slope: p = (1 + #|b_perm| ≥ |b_obs|) / 10,001.
  - Primary: shuffle the GL values across the 43 drills.
  - Secondary: shuffle the drill labels within measure. There are two versions:
    (i) **primary for the secondary model**: one shuffle of drill → GL, applied to every measure. This keeps the
    dependence between measures that share a drill.
    (ii) a separate shuffle for each measure, reported as a sensitivity check.
- 95% CI on the slope: t-based for weighted least squares (primary) and cluster-robust (secondary).
- Spearman rho: GL vs transfer r for the primary model. For the secondary model, GL vs Fisher z after demeaning
  the z values within measure (weighted mean).

## Decision rule
- **The specificity hypothesis passes** only if the primary slope is > 0 **and** the primary permutation p is < 0.05.
- It is **supported across measures** if the secondary slope is also > 0 with permutation (i) p < 0.05.
- Otherwise it fails. Report section 3 descriptively, with no specificity claim.

## Sensitivity checks (reported, but they do not decide the result)
(1) Leave out FORTY_YARD_DASH, which is the reference for (a). (2) A 3-part score, mean z(a, b, c).
(3) Unweighted ordinary least squares.

## Figure
Transfer r with its bootstrap CI against GL for peak_speed → g_top. Each point is labelled with a short drill
name, and the go route is highlighted. The title states the result honestly.
