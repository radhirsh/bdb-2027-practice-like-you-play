MIN_ROUTES, MIN_GAMES_TABLE, FEW_GAMES = 10, 8, 15
rpg = RT.groupby(['nfl_id', 'game_id']).top.agg(['max', 'size'])
gr = rpg[rpg['size'] >= MIN_ROUTES].rename(columns={'max': 'rt'})['rt'].reset_index()
st = gr.groupby('nfl_id').rt.agg(['mean', 'size', 'var'])
Q = W[['display_name', 'draft_year', 'draft_overall_pick', 'forty', 'combine_weight', 'go', 'c_top', 'go_event_id',
       'n_go']].join(st.rename(columns={'mean': 'route_top', 'size': 'games'}), how='inner').dropna(subset=BASE)
fitset = Q[Q.games >= 5]
mod0 = sm.OLS(fitset.route_top, sm.add_constant(fitset[BASE])).fit()          # forty + weight only (for comparison)
CLS = lambda d: pd.get_dummies(d.draft_year, prefix='y', drop_first=True, dtype=float)
Xfit = sm.add_constant(fitset[BASE].join(CLS(fitset)))
mod = sm.OLS(fitset.route_top, Xfit).fit()                                     # + draft-class fixed effects
print('Class effects on route top speed at fixed forty + weight (vs 2023): ' +
      ', '.join(f'{k[2:]} {v:+.2f} yd/s (p {mod.pvalues[k]:.2f})' for k, v in mod.params.items() if k.startswith('y_')))
Q['expected'] = mod.predict(sm.add_constant(Q[BASE].join(CLS(Q)), has_constant='add')[Xfit.columns])
Q['psoe_raw_nofe'] = Q.route_top - mod0.predict(sm.add_constant(Q[BASE]))
Q['psoe_raw'] = Q.route_top - Q.expected
s2w = (st.loc[Q.index, 'var'] * (st.loc[Q.index, 'size'] - 1)).sum() / (st.loc[Q.index, 'size'] - 1).sum()
Q['se2'] = s2w / Q.games
tau2 = max(Q.loc[Q.games >= 5, 'psoe_raw'].var() - Q.loc[Q.games >= 5, 'se2'].mean(), 1e-4)
Q['shrink'] = tau2 / (tau2 + Q.se2)
Q['psoe'] = Q.shrink * Q.psoe_raw
Q['psoe_sd'] = np.sqrt(tau2 * Q.se2 / (tau2 + Q.se2))
Q['lo80'], Q['hi80'] = Q.psoe - 1.2816 * Q.psoe_sd, Q.psoe + 1.2816 * Q.psoe_sd
Q = Q.sort_values('psoe', ascending=False)
dq = Q.dropna(subset=['go', 'psoe'])
tau2_0 = max(Q.loc[Q.games >= 5, 'psoe_raw_nofe'].var() - Q.loc[Q.games >= 5, 'se2'].mean(), 1e-4)
Q['psoe_nofe'] = tau2_0 / (tau2_0 + Q.se2) * Q.psoe_raw_nofe
Lc_ = Q[Q.go.notna() & (Q.games >= MIN_GAMES_TABLE)]
print(f'Spearman(PSOE with class FE, without) over the {len(Lc_)} table WRs = {stats.spearmanr(Lc_.psoe, Lc_.psoe_nofe)[0]:.2f}; '
      f'mean PSOE by class with FE {Lc_.groupby("draft_year").psoe.mean().round(2).to_dict()}, without '
      f'{Lc_.groupby("draft_year").psoe_nofe.mean().round(2).to_dict()}')
print(f'Expected route top speed = {mod.params.const:.2f} {mod.params.forty:+.2f} x forty {mod.params.combine_weight:+.4f} x weight '
      f'+ class effects (R2 {mod.rsquared:.2f}); {len(Q)} WRs ranked; within-player game SD {np.sqrt(s2w):.2f} yd/s; '
      f'between-player tau {np.sqrt(tau2):.2f} yd/s; r(Go-Route Speed, PSOE) = {dq[["go", "psoe"]].corr().iloc[0, 1]:+.2f} '
      f'(n {len(dq)})')
L = Q[Q.go.notna() & (Q.games >= MIN_GAMES_TABLE)]
show_ = pd.concat([L.head(10), L.tail(5)])
display(show_[['display_name', 'draft_year', 'forty', 'go', 'games', 'route_top', 'expected', 'psoe', 'lo80', 'hi80']].round(2))

# Table 1 (rendered as an image for the write-up)
L = L.assign(rank=np.arange(1, len(L) + 1))
show_ = pd.concat([L.head(10), L.tail(5)])
cells = [[str(r_['rank']), r_.display_name + (' †' if r_.games < FEW_GAMES else ''), str(int(r_.draft_year)), f'{r_.psoe:+.2f}', f'[{r_.lo80:+.2f}, {r_.hi80:+.2f}]',
          f'{r_.go:.2f}', f'{r_.forty:.2f}', 'UDFA' if pd.isna(r_.draft_overall_pick) else str(int(r_.draft_overall_pick)),
          str(int(r_.games))] for _, r_ in show_.iterrows()]
cells = [[c.replace('-', '−') if k_ != 1 else c for k_, c in enumerate(row_)] for row_ in cells]
tcols = ['Rank', 'WR', 'Class', 'PSOE\n(yd/s)', '80% interval', 'Go-Route\nSpeed (yd/s)', 'Forty (s)', 'Pick', 'Games']
fig, ax = plt.subplots(figsize=(12.5, 7.3)); ax.axis('off')
fig.subplots_adjust(left=0.02, right=0.98, top=0.835, bottom=0.03)
disp_ = cells[:10] + [['', '…'] + [''] * 7] + cells[10:]
tb = ax.table(cellText=disp_, colLabels=tcols, loc='upper center',
              cellLoc='center', colWidths=[0.06, 0.22, 0.07, 0.09, 0.16, 0.12, 0.08, 0.07, 0.07])
tb.auto_set_font_size(False); tb.set_fontsize(12.5); tb.scale(1, 1.75)
for (r_, c_), cell in tb.get_celld().items():
    cell.set_edgecolor('white')
    if r_ == 0:
        cell.set_facecolor(DGREY); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
        cell.set_height(cell.get_height() * 1.4)
    else:
        cell.set_facecolor('#F2F2F2' if r_ % 2 else 'white')
        if disp_[r_ - 1][1].replace(' †', '') in {S.display_name[p] for p in PAIR}:
            cell.get_text().set_fontweight('bold')
    if c_ == 1 and r_ > 0:
        cell.get_text().set_ha('left'); cell._loc = 'left'
fig.text(0.01, 0.975, 'Play Speed over Expected (PSOE): who plays faster than his forty, weight and class predict',
         fontsize=16, fontweight='bold', va='top')
fig.text(0.01, 0.93, f'Top 10 and bottom 5 of the {len(L)} WRs with a Combine go rep and at least {MIN_GAMES_TABLE} games '
         f'({len(Q)} WRs have a PSOE). Expectation includes draft-class\nfixed effects; shrunk toward 0; where 80% intervals '
         f'overlap, the order is not meaningful. Low PSOE is a prompt to check role and health, not a verdict.', fontsize=12,
         color=DGREY, va='top')
fig.canvas.draw()
bb_t = tb.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
fig.text(0.01, bb_t.y0 - 0.02, f'† fewer than {FEW_GAMES} games; interval wider. Games = regular-season games with >= {MIN_ROUTES} '
         'routes.', fontsize=11, color='black', ha='left', va='top')
fig.text(0.01, bb_t.y0 - 0.06, SRC + ' | regular season; empirical-Bayes shrinkage; PSOE does not predict receiving production',
         fontsize=10, color=DGREY, ha='left', va='top')
fig.savefig(FIG + 'table1_psoe_leaderboard.png', dpi=200, bbox_inches='tight', pad_inches=0.12); plt.show()