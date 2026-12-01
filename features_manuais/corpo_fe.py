# Features novas: informação dos swaps que não está nas 90 colunas.
CURVE_EXTRA = ['failed', 'fee', 'num_signatures', 'tip_index', 'max_amount_in', 'quote_coin_amount',
               'instruction_type', 'parent_program', 'signature']
AMM_EXTRA = ['fee', 'num_signatures', 'is_exact_quote', 'quote_token_amount_limit', 'user_quote_amount',
             'parent_program', 'signature']


def _prio(d):
    return (d.fee.astype(float) - 5000.0 * d.num_signatures.astype(float)).clip(lower=0) / 1e9


def _entropia(d, key):
    k = d.groupby(['mint', key], sort=False).size()
    p = k / k.groupby(level=0).transform('sum')
    return (-(p * np.log(p))).groupby(level=0).sum()


def fe_features(c_all, a):
    # c_all: curva até a migração, inclusive transações que falharam. a: pool, até 60 s.
    idx = pd.Index(a.mint.unique())
    c_all = c_all.drop_duplicates(['signature', 'mint', 'direction', 'failed'])
    c_all = c_all.assign(prio=_prio(c_all), buy=c_all.direction.astype(str).str.lower().str.startswith('b').astype(bool),
                         pp=c_all.parent_program.fillna('direto').astype(str))
    ok, bad = c_all[c_all.failed == 0], c_all[c_all.failed == 1]
    b = ok[ok.buy]
    F = pd.DataFrame(index=idx)

    def r(s):
        return s.reindex(idx)

    # gorjeta e taxa de prioridade na curva
    F['fm_tip_share'] = r((b.tip_index >= 0).groupby(b.mint).mean())
    l60 = b[b.ts_rel > -60]
    F['fm_tip_share_l60'] = r((l60.tip_index >= 0).groupby(l60.mint).mean())
    gb = b.groupby('mint')
    F['fm_prio_med'] = r(np.log1p(gb.prio.median() * 1e4))
    F['fm_prio_p90'] = r(np.log1p(gb.prio.quantile(.9) * 1e4))
    F['fm_prio_rel'] = r((b.prio / b.sol.clip(lower=1e-4)).groupby(b.mint).median())
    # tentativas com falha na curva (demanda que não entrou)
    l10 = c_all[c_all.ts_rel > -600]
    lb = l10[l10.buy]
    F['fm_fail_ratio'] = r(lb.groupby('mint').failed.mean())
    fb = bad[bad.buy]
    F['fm_fail_buys_l60'] = np.log1p(r(fb[fb.ts_rel > -60].groupby('mint').size()).fillna(0))
    fw = fb[['mint', 'wallet']].drop_duplicates()
    sw = b[['mint', 'wallet']].drop_duplicates().assign(ok=1)
    fr = fw.merge(sw, on=['mint', 'wallet'], how='left')
    F['fm_fail_frustrados'] = r(fr.ok.isna().groupby(fr.mint).mean())
    sl = l10[~l10.buy]
    F['fm_fail_sell_share'] = r(sl.groupby('mint').failed.mean())
    # folga de preço aceita nas compras com teto de gasto
    s = b[b.instruction_type.isin(['buy', 'buy_v2', 'buy_v3']) & (b.quote_coin_amount > 0)]
    slack = ((s.max_amount_in.astype(float) - s.quote_coin_amount) / s.quote_coin_amount).clip(0, 10)
    F['fm_slip_med'] = r(slack.groupby(s.mint).median())
    F['fm_slip_p90'] = r(slack.groupby(s.mint).quantile(.9))
    # programa de origem (bots e roteadores)
    F['fm_rota_entropia'] = r(_entropia(b, 'pp'))
    F['fm_rota_direta'] = r((b.pp == 'direto').groupby(b.mint).mean())
    # snipers: compradores dos primeiros 5 s da curva e o que ainda seguram no snapshot
    ini = ok.groupby('mint').ts_rel.transform('min')
    sn = ok[ok.buy & (ok.ts_rel <= ini + 5)]
    tot_buy = r(gb.sol.sum())
    F['fm_snipe_sol'] = r(sn.groupby('mint').sol.sum()) / tot_buy.where(tot_buy > 0)
    bought = sn.groupby(['mint', 'wallet']).tok.sum()
    a_buy = a.direction.astype(str).str.upper().str.startswith('B').to_numpy(dtype=bool)
    fluxo = pd.concat([pd.DataFrame({'mint': ok.mint.values, 'wallet': ok.wallet.values,
                                     'net': np.where(ok.buy, ok.tok, -ok.tok)}),
                       pd.DataFrame({'mint': a.mint.values, 'wallet': a.signing_wallet.values,
                                     'net': np.where(a_buy, a.tok, -a.tok)})])
    net = fluxo.groupby(['mint', 'wallet']).net.sum().reindex(bought.index).fillna(0).clip(lower=0)
    held = pd.concat([net, bought], axis=1).min(axis=1).groupby(level=0).sum()
    comprado = bought.groupby(level=0).sum()
    F['fm_snipe_hold'] = r(held / comprado.where(comprado > 0))
    # pool: taxa, folga da venda, rotas, retenção
    a = a.assign(prio=_prio(a), buy=a_buy, pp=a.parent_program.fillna('direto').astype(str))
    ab, av = a[a.buy], a[~a.buy]
    F['fa_prio_med'] = r(np.log1p(ab.groupby('mint').prio.median() * 1e4))
    F['fa_prio_p90'] = r(np.log1p(ab.groupby('mint').prio.quantile(.9) * 1e4))
    early = ab[ab.ts_rel < 15]
    b10 = b[b.ts_rel > -600]
    F['fa_prio_vs_curva'] = (r(np.log1p(early.groupby('mint').prio.median() * 1e4))
                             - r(np.log1p(b10.groupby('mint').prio.median() * 1e4)))
    vend = av[(av.is_exact_quote == 0) & (av.user_quote_amount > 0)]
    vs = ((vend.user_quote_amount - vend.quote_token_amount_limit) / vend.user_quote_amount).clip(-1, 1)
    F['fa_folga_venda'] = r(vs.groupby(vend.mint).median())
    F['fa_exato'] = r(ab.groupby('mint').is_exact_quote.mean())
    F['fa_rota_entropia'] = r(_entropia(ab, 'pp'))
    cw = b[['mint', 'wallet']].drop_duplicates().rename(columns={'wallet': 'signing_wallet'})
    pb = ab[['mint', 'signing_wallet']].drop_duplicates().assign(volta=1)
    cv = cw.merge(pb, on=['mint', 'signing_wallet'], how='left')
    F['fa_curva_volta'] = r(cv.volta.notna().groupby(cv.mint).mean())
    vv = av.merge(cw.assign(da_curva=1), on=['mint', 'signing_wallet'], how='left')
    tot_v = r(av.groupby('mint').sol.sum())
    F['fa_venda_da_curva'] = r(vv[vv.da_curva.notna()].groupby('mint').sol.sum()).fillna(0) / tot_v.where(tot_v > 0)
    ps = ab[ab.slot == ab.groupby('mint').slot.transform('min')]
    tot_b = r(ab.groupby('mint').sol.sum())
    F['fa_primeiro_slot'] = r(ps.groupby('mint').sol.sum()) / tot_b.where(tot_b > 0)
    late = ab[ab.ts_rel >= 30][['mint', 'signing_wallet']].drop_duplicates()
    pre = ab[ab.ts_rel < 30][['mint', 'signing_wallet']].drop_duplicates().assign(x=1)
    lw = late.merge(pre, on=['mint', 'signing_wallet'], how='left')
    F['fa_novos_fim'] = r(lw.x.isna().groupby(lw.mint).mean())
    return F


FAMILIAS = {
    'taxas': ['fm_tip_share', 'fm_tip_share_l60', 'fm_prio_med', 'fm_prio_p90', 'fm_prio_rel',
              'fa_prio_med', 'fa_prio_p90', 'fa_prio_vs_curva'],
    'falhas': ['fm_fail_ratio', 'fm_fail_buys_l60', 'fm_fail_frustrados', 'fm_fail_sell_share'],
    'slippage': ['fm_slip_med', 'fm_slip_p90', 'fa_folga_venda', 'fa_exato'],
    'rotas': ['fm_rota_entropia', 'fm_rota_direta', 'fa_rota_entropia'],
    'snipers': ['fm_snipe_sol', 'fm_snipe_hold'],
    'retencao': ['fa_curva_volta', 'fa_venda_da_curva', 'fa_primeiro_slot', 'fa_novos_fim']}
NOVAS = [f for v in FAMILIAS.values() for f in v]
