# Evidence so far (NFL Big Data Bowl 2027: Combine tracking → regular-season performance)

Rubric: Football 30 (usable by teams, handles football complexity, unique), Data Science 30 (correct, claims backed, appropriate models, innovative), Writeup 20, Data Viz 20. ≤2,000 words, <10 figures/tables, public Kaggle notebook. Judges = analysts from the 32 NFL teams. Gate: must use Combine tracking AND link it to regular-season performance. Deadline Jan 6, 2027.

## Winning patterns from BDB 2020–2026 (research agent)
1. One narrow, football-native question (one role, one moment). 2. Actual-minus-expected metric with a counterfactual baseline. 3. Shrinkage / reliability (ICC) for player ratings. 4. Simple baselines, honest validation, report base rates and uncertainty. 5. Value = what the metric is used for, not model accuracy. 6. Memorable title + branded metric name. 7. Named-player leaderboard + 1–2 film/animated case plays. 8. Animation of the metric within a play. 9. Explicit coaching/scouting use. 10. Stated limitations, concise prose, polished visuals.
Crowding in 2027 public notebooks: 40-yard burst/acceleration, first-step pass rush, route braking, reliability ("One Rep Is Not a Measurement", "What Repeats Is What Transfers"). Less crowded: deceleration, change of direction, position-drill → game translation.
Host notes: external public data OK; `a` is never negative (derive signed accel from x/y); `dis` may be metres in combine_tracking vs yards in game_tracking (verify).

## Literature (research agent)
No public study of drill-level Combine tracking. Useful methods: Samozino/Morin sprint profile (Clark et al. 2019 on Combine), change-of-direction deficit (Nimphius 2016), deceleration deficit, ICC thresholds (Koo & Li: <0.5 poor, 0.5–0.75 moderate, 0.75–0.9 good), disattenuation, MDC. Pitfalls: 10 Hz differentiation noise, start definition, restricted sample (drafted rookies only), small n per position.

## Results (all with position + weight controls unless noted)
- WR/TE route-drill cut efficiency (speed kept through a cut beyond turn angle): split-half ≈ 0 → noise. analysis/model.py
- In games, WRs who brake harder into cuts separate more (r +0.24); those who keep speed separate less (r −0.25). Separation over expected (soe) = separation_at_pass_forward residual after route×coverage, cushion, dropback, alignment, down/distance. analysis/model.py, evaluate.py
- 40-yard "build-up time" t90 → WR soe: r +0.24 raw, dies with weight/TE/pick controls (p 0.09–0.20); effect on short not deep routes. analysis/robust.py
- Pass rushers: stopwatch forty/10-yd split predict pressure rate within position+weight (p 0.004); drill-tracking first-step acceleration adds nothing. analysis/dline.py, dline_control.py
- OL: nothing predicts pressure allowed over expected (not even pick). analysis/oline.py
- Virtual tests: position-drill tracking rebuilds skipped tests only slightly (forty CV R² 0.85 size+pos → 0.88). analysis/virtual.py
- Game top speed: very reliable (season 0.96); stopwatch forty predicts it modestly; all-drill average drill speed doesn't. analysis/speed_ratio.py, drill_speed.py
- SPRINT PROFILE (agents/sprint/): v(t)=vmax(1−e^(−t/τ)) fits every 40 (R² 0.995). vmax ≈ forty (r −0.97). τ (rise time) independent of forty, reliability 0.65. τ predicts rusher pressure beyond forty+weight+position: b −0.33 SD/SD, p 0.002, Holm 0.095 (48 tests), n 80; holds with pick, getoff control, outlier removal, Spearman; by class: 2023 +0.10, 2024 −0.45 (p .02), 2025 −0.09; leave-one-draft-class-out adds 13.4% SSE reduction, improving all 3 classes. Hidden talent (starts/snaps beyond pick): null.
- DB (agents/db/): Combine backpedal-45 measures unreliable (≤0.52; post-plant speed 0.28–0.34). In-game DB backpedal transitions very reliable (0.57–0.88; 30,734 transitions, 115 DBs). Combine post-plant speed 0.5 s → same in games β 0.25 [0.08,0.41] p .003 Holm .056 (17 tests); 1.0 s β 0.23 (p .018), with forty control β 0.30 p .0009 (exploratory). Throw reaction/closing: no transfer. Hidden talent across all positions: tracking makes CV prediction of starts WORSE; over-performers share no trait.
- SIGNAL MAP (agents/audit/signal_map_full.csv): 43 drills × 9 measures; only 9 drills have ≥30 players with repeat attempts. 215 transfer tests, median r 0.02; 7 survive BH q<0.1 (2 negative). Trust: forty peak speed (rel 0.95, r 0.25, but ΔR² over stopwatch 0.001), WR gauntlet peak speed (rel 0.75, r 0.28, ΔR² +0.03 [−0.02,0.09]), DB backpedal-45 peak accel (rel 0.55, r 0.17), OL deep-short pull peak speed (proxy rel 0.65, r 0.19). WR go-route peak speed → game top speed r 0.51 [0.32,0.66], q .054, ΔR² +0.09 [0.01,0.14] n 71, but proxy reliability 0.20 (few repeats). WR route-drill peak accel → in-game accel NEGATIVE (r −0.3 to −0.42).

Data: data/nfl-big-data-bowl-2027/*.csv and cached parquet in data/ and analysis/agents/*/ (see each folder). Python: .venv\Scripts\python.exe from the project root.
