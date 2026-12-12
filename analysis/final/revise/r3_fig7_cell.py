CH = W[['go', 'forty', 'combine_weight', 'g_top', 'log_pick']].copy()
CH = CH[CH.index.isin(S.index)]
CH['routes_pg'] = RT.groupby(['nfl_id', 'game_id']).size().groupby('nfl_id').mean()
r2_ = pp[pp.route_ran.notna() & pp.nfl_id.isin(WR_IDS)]
prod = r2_.groupby('nfl_id').agg(routes=('play_id', 'size'), tgt=('target', 'sum'), yds=('rec_yards', 'sum'))
prod = prod[prod.routes >= 50]
CH['yprr'] = prod.yds / prod.routes; CH['tprr'] = prod.tgt / prod.routes


def zols(d, yv, xv, ctrl):
    d = d.dropna(subset=[yv, xv] + ctrl).copy()
    for c in [yv, xv] + ctrl: d[c] = z(d[c])
    m = smf.ols(f'{yv} ~ {xv} + ' + ' + '.join(ctrl), d).fit(cov_type='HC3', use_t=True)
    lo, hi = m.conf_int().loc[xv]
    return dict(n=len(d), beta=m.params[xv], lo=lo, hi=hi, p=m.pvalues[xv])


FW = ['forty', 'combine_weight']
CHR = [dict(link='Link 1', label='Go-Route Speed → game top speed', **zols(CH, 'g_top', 'go', FW))]
for yv, ylab in (('yprr', 'yards/route'), ('tprr', 'targets/route')):
    CHR.append(dict(link='Link 2', label=f'Game top speed → {ylab}', **zols(CH, yv, 'g_top', FW)))
    CHR.append(dict(link='Link 2', label='   ... + draft slot', **zols(CH, yv, 'g_top', FW + ['log_pick'])))
    CHR.append(dict(link='Link 2', label='   ... + routes/game (may over-control)', **zols(CH, yv, 'g_top', FW + ['routes_pg'])))
for yv, ylab in (('yprr', 'yards/route'), ('tprr', 'targets/route')):
    CHR.append(dict(link='Direct', label=f'Go-Route Speed → {ylab}', **zols(CH, yv, 'go', FW)))
CHR = pd.DataFrame(CHR)
assert abs(CHR.beta[0] - prim['beta']) < 1e-9          # link 1 is the frozen model
display(CHR.round(4))
print(f"r(game top speed, routes/game) {CH[['g_top', 'routes_pg']].corr().iloc[0, 1]:+.2f}; "
      f"r(log pick, routes/game) {CH[['log_pick', 'routes_pg']].corr().iloc[0, 1]:+.2f}")

# Figure 7: where the chain breaks
fig, ax = plt.subplots(figsize=(12, 0.55 * len(CHR) + 2.9))
fig.subplots_adjust(left=0.33, right=0.69, top=0.89, bottom=0.15)
for k_, r_ in CHR.iloc[::-1].reset_index(drop=True).iterrows():
    ok1 = r_.lo > 0 or r_.hi < 0
    col = BLUE if (ok1 and r_.link == 'Link 1') else (ORANGE if ok1 else GREY)
    ax.plot([r_.lo, r_.hi], [k_, k_], color=col, lw=2.5)
    ax.plot(r_.beta, k_, 'o', color=col, ms=9, mfc=col if ok1 else 'white', mew=2)
    fci_ = lambda v: f'{v:+.3f}' if abs(v) < 0.01 else f'{v:+.2f}'      # 3 decimals when a bound is near 0
    ax.text(1.03, k_, f'{r_.beta:+.2f} [{fci_(r_.lo)}, {fci_(r_.hi)}]  p ' + ('< .001' if r_.p < .001 else f'{r_.p:.3f}')
            + f'  n {r_.n}',
            transform=ax.get_yaxis_transform(), va='center', fontsize=11, color=DGREY)
ax.set_yticks(range(len(CHR)), list(CHR.label.iloc[::-1]), fontsize=12)
ax.axvline(0, color='black', lw=1); ax.set_xlim(-0.75, 0.85); ax.set_xticks([-0.5, 0, 0.5])
ax.set_xlabel('Standardised beta (95% CI, HC3); controls: forty + weight (+ listed)')
fig.text(0.01, 0.975, 'Go-Route Speed reaches game speed; game speed → yards/route does not survive draft slot',
         fontsize=15.5, fontweight='bold', va='top')
foot(fig, 'regular season; frozen-model WRs (n 63), production rows need >= 50 routes; hollow = CI includes 0;\n'
          'blue = holds; orange = raw link that does not survive draft slot; [ ] = 95% CI')
save(fig, 'fig7_chain.png')