# SELECTION: who has a Combine go rep, who reaches the frozen model, and does that relate to draft pick?
CWR = cr_raw[cr_raw.combine_position == 'WR'].set_index('nfl_id')
CWR = CWR[CWR.draft_year.between(2023, 2025)]
go_any = set(ct.loc[ct.drill_name == 'GO_ROUTE_RIGHT', 'nfl_id'].astype(int))
SEL = pd.DataFrame({'draft_year': CWR.draft_year, 'pick': pl.draft_overall_pick.reindex(CWR.index)})
SEL['go_rep'] = SEL.index.isin(go_any)
SEL['go_measured'] = SEL.index.isin(go_best.index)
SEL['g5'] = SEL.index.isin(W.index[W.g_top.notna()])           # >= 5 regular-season games (g_top defined)
SEL['model'] = SEL.index.isin(S.index)
SEL['drafted'] = SEL.pick.notna()
print(f"Combine WRs 2023-25 in the data: {len(SEL)} (by class {SEL.draft_year.value_counts().sort_index().to_dict()})")
print(f"  with >= 1 go-route rep in Combine tracking: {SEL.go_rep.sum()} ({100 * SEL.go_rep.mean():.0f}%); "
      f"with a measured Go-Route Speed: {SEL.go_measured.sum()}")
print(f"  of those with a go rep: {(SEL.go_rep & SEL.g5).sum()} have >= 5 regular-season games; "
      f"{(SEL.go_rep & SEL.model).sum()} are in the frozen model (>= 5 games + forty + weight)")
print(f"  without a go rep: {(~SEL.go_rep).sum()}, of whom {(~SEL.go_rep & SEL.g5).sum()} have >= 5 regular-season games")
for lab, msk_ in (('go rep', SEL.go_rep), ('no go rep', ~SEL.go_rep)):
    d_ = SEL[msk_]
    print(f"  {lab:9s}: n {len(d_)}, undrafted {(~d_.drafted).sum()} ({100 * (~d_.drafted).mean():.0f}%), "
          f"drafted median pick {d_.pick.median():.0f} (IQR {d_.pick.quantile(.25):.0f}-{d_.pick.quantile(.75):.0f})")
mw_ = stats.mannwhitneyu(SEL.pick[SEL.go_rep & SEL.drafted], SEL.pick[~SEL.go_rep & SEL.drafted], alternative='two-sided')
fe_ = stats.fisher_exact(pd.crosstab(SEL.go_rep, SEL.drafted).to_numpy())
print(f"  pick, drafted only (go rep vs none): Mann-Whitney U {mw_.statistic:.0f}, p {mw_.pvalue:.3f}; "
      f"undrafted share (go rep vs none): Fisher exact p {fe_[1]:.3f}")
gr_ = SEL[SEL.go_rep]
mw2_ = stats.mannwhitneyu(gr_.pick[gr_.model & gr_.drafted], gr_.pick[~gr_.model & gr_.drafted], alternative='two-sided')
fe2_ = stats.fisher_exact(pd.crosstab(gr_.model, gr_.drafted).to_numpy())
print(f"  among go-rep WRs, model vs not: drafted median pick {gr_.pick[gr_.model].median():.0f} vs "
      f"{gr_.pick[~gr_.model].median():.0f} (Mann-Whitney p {mw2_.pvalue:.3f}); undrafted {(~gr_.drafted[gr_.model]).sum()}"
      f"/{gr_.model.sum()} vs {(~gr_.drafted[~gr_.model]).sum()}/{(~gr_.model).sum()} (Fisher p {fe2_[1]:.3f})")

# Go-Route Speed vs FE PSOE (leaderboard sample) and where per-game maxima happen
Lt_ = Q[Q.go.notna() & (Q.games >= MIN_GAMES_TABLE)]
print(f"r(Go-Route Speed, FE PSOE): all ranked WRs with a go rep {dq[['go', 'psoe']].corr().iloc[0, 1]:+.3f} (n {len(dq)}); "
      f"the {len(Lt_)} table WRs {Lt_[['go', 'psoe']].corr().iloc[0, 1]:+.3f} "
      f"(Spearman {stats.spearmanr(Lt_.go, Lt_.psoe)[0]:+.3f})")
imax_ = G.loc[G.dropna(subset=['top']).groupby(['nfl_id', 'game_id']).top.idxmax()]
imax_ = imax_.assign(no_catch=imax_.route_ran.notna() & ~(imax_.rec_yards.fillna(0) > 0),
                     no_reception=imax_.route_ran.notna() & imax_.rec_yards.isna())
per_ = imax_.groupby('nfl_id')[['no_catch', 'no_reception']].mean()
for lab, ids_ in (('all WRs with REG games', per_.index), ('frozen-model WRs (n 63)', S.index)):
    p_ = per_.loc[per_.index.intersection(ids_)]
    im_ = imax_[imax_.nfl_id.isin(ids_)]
    print(f"Per-game maxima on a route with no catch, {lab}: pooled {100 * im_.no_catch.mean():.1f}% of "
          f"{len(im_):,} player-games; per-player mean {100 * p_.no_catch.mean():.1f}%, median "
          f"{100 * p_.no_catch.median():.1f}% (n {len(p_)}); strict (no reception row at all) pooled "
          f"{100 * im_.no_reception.mean():.1f}%")
