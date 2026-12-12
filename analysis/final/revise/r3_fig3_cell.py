# Figure 3: the specificity test
SHORT = {'FORTY_YARD_DASH:FORTY_YARD_DASH': 'Forty', 'WR:GO_ROUTE_RIGHT': 'WR go route', 'WR:GAUNTLET_DRILL': 'WR gauntlet',
         'SHORT_SHUTTLE:SHORT_SHUTTLE': 'Shuttle', 'THREE_CONE_DRILL:THREE_CONE_DRILL': '3-cone', 'DB:BOX_DRILL': 'DB box',
         'DB:BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION': 'DB BP45',
         'TE:GAUNTLET_DRILL': 'TE gauntlet'}
Q3 = PSR.assign(GL=PSR.drill.map(GLT.GL))
FORTY_ = 'FORTY_YARD_DASH:FORTY_YARD_DASH'
fig, ax = plt.subplots(figsize=(10, 6.8))
ax.axhline(0, color=LGREY, lw=1)
for _, r_ in Q3.iterrows():
    hi_ = r_.drill == 'WR:GO_ROUTE_RIGHT'
    ax.plot([r_.GL, r_.GL], [r_.transfer_lo, r_.transfer_hi], color=BLUE if hi_ else LGREY, lw=2 if hi_ else 1.2, zorder=1)
    ax.scatter(r_.GL, r_.transfer_r, s=r_.n_transfer * (1.4 if hi_ else 0.9), color=BLUE if hi_ else GREY,
               edgecolor='black' if hi_ else 'white', lw=1 if hi_ else .6, zorder=3 if hi_ else 2, alpha=1 if hi_ else .8)
    if r_.drill in SHORT and r_.drill != FORTY_:
        ax.annotate(SHORT[r_.drill], (r_.GL, r_.transfer_r), xytext=(7, -4 if not hi_ else 6), textcoords='offset points',
                    fontsize=11 if not hi_ else 13, color=BLUE if hi_ else DGREY, fontweight='bold' if hi_ else 'normal')
xg = np.linspace(Q3.GL.min(), Q3.GL.max(), 50)
ax.plot(xg, np.tanh(sm.WLS(Q3.z, sm.add_constant(Q3.GL), weights=Q3.w).fit().predict(sm.add_constant(xg))), color=ORANGE,
        lw=2.5, zorder=4, label=f'all 43 drills: slope {pr_["slope"]:+.3f}, permutation p {pr_["p_perm"]:.4f}')
# sensitivity fit without the forty (dashed), over the range of the remaining drills
Q3n = Q3[Q3.drill != FORTY_]
nf_ = SPEC['sens: primary without the forty']
fnf_ = sm.WLS(Q3n.z, sm.add_constant(Q3n.GL), weights=Q3n.w).fit()
assert abs(fnf_.params.iloc[1] - nf_['slope']) < 1e-9
xg2 = np.linspace(Q3n.GL.min(), Q3n.GL.max(), 50)
ax.plot(xg2, np.tanh(fnf_.predict(sm.add_constant(xg2))), color='black', lw=1.6, ls=(0, (4, 3)), zorder=5,
        label=f'without the forty: slope {nf_["slope"]:+.3f}, permutation p {nf_["p_perm"]:.4f}')
ax.legend(loc='upper left', frameon=False, fontsize=10.5, handlelength=2.6)
# the forty: why it sits at the top of the score
rf_ = Q3[Q3.drill == FORTY_].iloc[0]
ax.annotate('Forty: top of the score because it reaches top speed\nafter the longest straight run-up (40 yd)',
            (rf_.GL, rf_.transfer_r), xytext=(rf_.GL + 0.05, -0.13), textcoords='data', ha='right', va='top', fontsize=10.5,
            color=DGREY, arrowprops=dict(arrowstyle='-', color=GREY, lw=0.9, shrinkA=2, shrinkB=6))
ax.set_xlabel('Game-likeness score (fixed before testing transfer; Combine tracking only)')
ax.set_ylabel('Top-speed transfer to games\n(partial r)')
ax.set_title(f'Supporting evidence: drills that look more like a game rep transfer more top speed\n'
             f'slope {pr_["slope"]:+.3f} per SD of game-likeness (Fisher-z units), permutation p {pr_["p_perm"]:.4f}, '
             f'{pr_["n_drills"]} drills', loc='left', fontsize=13.5)
foot(fig, f'top speed only (all-measure test p {se2["p_perm_shared"]:.2f}); without go route + forty p '
          f'{SPEC["post hoc: without the go route and the forty"]["p_perm"]:.3f};\nrun-up component alone p '
          f'{SPEC["post hoc: (b) run-up only"]["p_perm"]:.4f}; score fixed after the signal map, before this test; '
          'bars = 95% bootstrap CI; regular-season games')
fig.tight_layout(rect=(0, 0.07, 1, 1)); save(fig, 'fig3_specificity.png')
