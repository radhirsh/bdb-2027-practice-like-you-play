# Signal or Static: How Many Reps Make a Combine Number Real? (metric: **R75**, "Reps to Trust")

**Hybrid framing.** The audit is the frame. The hero is **R75**: the reps a player must run for reliability 0.75 (Spearman–Brown from single-rep ICC). A, B and D appear as spotlight rows.

## Question
For each position, which Combine tracking measures are signal? Of the rest, which are fixable noise (more reps), and which are the wrong test (no rep count helps)?

## Evidence (new: `debate/C/reps_needed.py`)
- **Almost no drill is repeated.** Of 43 drills, 7 give at least half their players a second rep. The median share repeated is **6.8%**.
- **Transfer is rare.** 215 drill→game tests (position + weight controls) have median r **0.02**. 7 pass BH q<0.1, and 2 of those are negative.
- **R75 across 81 test-retest cells:** median **6.2 reps**. Only **13/81** reach 0.75 in the 2 reps given today.
  - Forty peak speed: 0.27.
  - TE gauntlet peak speed: 1.26.
  - WR gauntlet peak speed: **1.83 [1.10, 3.40]**.
  - DL pass-rush peak speed: 3.35 [1.26, 10.65].
  - DB-45 peak accel: 4.88 [2.91, 9.79].
- **Noise vs construct (disattenuated r):** of 31 measures with a game analogue, only **8** reach |r_true| ≥ 0.2.
  - WR gauntlet speed: 0.28 → **0.33 [0.08, 0.55]**. DB-45 accel: 0.17 → 0.23.
  - DB-45 peak decel has ICC 0.78 but r_true 0.09. It is the wrong test, not too few reps.
- **Rep order:** OL pass-rush drop rep 2 v10 shifts **+1.49 SD**, and rep1–rep2 r is −0.01. These are likely mirrored or other-side reps. Under consistency ICC, DB-45 speed R75 drops from 6.1 to 2.3.
- **Spotlights:**
  - WR go-route speed → game top speed: r 0.51 [0.32, 0.66], ΔR² over forty +0.09, n 71.
  - DB post-plant speed: β 0.25 [0.08, 0.41], Holm 0.056.
  - Pass-rush τ: −0.33 SD/SD, Holm 0.095.

## Use
- **Teams:** a per-position trust/ignore card, with R75 printed on every cell.
  - Trust: WR gauntlet and go-route speed, and DB-45 accel (weak).
  - Ignore: route-drill accel, which is *negative* against game accel (r −0.30 to −0.42).
- **League office (runs the Combine):** a rep budget.
  - WR gauntlet: 2 reps.
  - DL pass-rush drill: 3–4 reps.
  - Retire construct-dead readouts.
  - Log rep direction so mirrored reps are not treated as retests.

## Figures
1. Signal map: reliability × disattenuated transfer, bubble = ΔR².
2. R75 dumbbell with CIs and lines at 1 and 2 reps (draft: `reps_needed.png`).
3. Noise-vs-construct arrows, observed → disattenuated r.
4. Trust/ignore heatmap, position × measure.
5. Spotlight: WR go-route speed vs game top speed, with named players.
6. Spotlight: DB plant-drive and τ, with draft-class CIs.
7. **Animation:** a DB's two DB-45 reps as ghost trails. Simulated reps 3…k (from the ICC) then narrow a true-score band until it crosses 0.75 at R75.

## Weaknesses → handling
- **Crowding:** the public notebooks stop at "one rep isn't enough". We add:
  - R75 with CIs
  - the noise/construct split
  - rep order
  - a league audience.
- **No actual-minus-expected metric:** the WR spotlight uses game speed over forty-expected speed.
- **Coverage:** R75 exists for 9 drills only. Proxy cells are labelled.
- **Sample:** restricted and small (n 40–375). CIs are shown everywhere.
- **"Everything's null":** lead with the 8 real signals and the rep budget.

## Self-score
Football 7 · Data Science 8 · Writeup 7 · Viz 7 (≈74).

## Why A, B, D should be subsumed
- **A:** Combine reliability is 0.28–0.34, so R75 is about 12–14 reps, against 1 rep today. A DB leaderboard would rank mostly noise, and Holm 0.056 across 17 tests is fragile.
- **B:** τ passes only Holm 0.095 across 48 tests, n 80. By class it is +0.10 / −0.45 / −0.09, so one class carries it. That invites a forking-paths critique when presented alone.
- **D:** the strongest effect, but its reliability is a 0.20 proxy with 7% repeats. r 0.51 at reliability 0.20 is implausible, so it needs the audit to explain it.
