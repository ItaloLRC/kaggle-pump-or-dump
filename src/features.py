# %% [markdown]
# # Pump or Dump
#
# 90 features por token, calculadas só com o que existe até a decisão (60 s após a migração). As features que
# usam outros tokens só consideram os já resolvidos (`mt <= mt do token - 3600`).
#
# Partiu do notebook oficial *Pump or Dump 1: Minimal submission*, com ideias das soluções abertas de Petro S,
# emoslut e viktorparamonov.

# %%
import os, gc, re, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
warnings.filterwarnings('ignore')
T0 = time.time()

DATA = next(p for p in ['/kaggle/input/competitions/memecoins-pump-or-dump', '/kaggle/input/memecoins-pump-or-dump',
                        'data'] if os.path.exists(f'{p}/train.csv'))
train = pd.read_csv(f'{DATA}/train.csv').rename(columns={'finalx': 'final_x'})
test = pd.read_csv(f'{DATA}/test.csv')
arch = (pd.read_csv(f'{DATA}/train_archive.csv').rename(columns={'finalx': 'final_x'})
        if os.path.exists(f'{DATA}/train_archive.csv') else train.iloc[:0].copy())
for _d in (train, test, arch):
    _d['day'] = pd.to_datetime(_d.mt, unit='s').dt.strftime('%Y-%m-%d')
LAB = (pd.concat([arch[['mint', 'mt', 'max_x', 'final_x', 'day']], train[['mint', 'mt', 'max_x', 'final_x', 'day']]],
                 ignore_index=True).drop_duplicates('mint', keep='last'))
LAB = LAB[~LAB.mint.isin(set(test.mint))].reset_index(drop=True)

# Grava uma submissão zerada antes de tudo: um erro adiante ainda deixa um arquivo válido.
pd.DataFrame({'mint': test.mint, 'tp': 0.0}).to_csv('submission.csv', index=False)

WIN = 3600                               # o resultado de um token só é conhecido 1 h depois
EMBARGO = 7200                           # o treino termina 2 h antes do dia avaliado
SUPPLY = 1e9
WSOL = 'So11111111111111111111111111111111111111112'
LGB_PARAMS = dict(n_estimators=600, learning_rate=.02, num_leaves=7, min_child_samples=150, subsample=.7,
                  subsample_freq=1, colsample_bytree=.3, reg_lambda=10, verbosity=-1, n_jobs=4)
print(f'treino {len(train)} ({train.day.min()} a {train.day.max()}) | arquivo {len(arch)} | teste {len(test)}')

# %% [markdown]
# ## Fitas: curva e primeiro minuto no pool
#
# Lê um dia por vez, só com as colunas necessárias. `E_POOL` e `E_CURVE` guardam quem comprou cada token, para
# as features de reputação.

# %%
CURVE_COLS = ['mint', 'ts_rel', 'direction', 'sol', 'tok', 'wallet']
AMM_COLS = ['mint', 'ts_rel', 'slot', 'direction', 'sol', 'tok', 'new_price', 'signing_wallet', 'fee_payer',
            'base_token', 'pool_base_token_reserves_before', 'pool_quote_token_reserves_before',
            'pool_base_token_reserves_after', 'pool_quote_token_reserves_after']


def tape_path(day, table):
    for path in (f'{DATA}/trades/day={day}/{table}.parquet', f'{DATA}/day_{day}_{table}.parquet'):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f'{table} for {day}')


def safe_div(a, b):
    return a / b.astype(float).where(b != 0)


def curve_features(c):
    is_buy = c.direction.astype(str).str.lower().str.startswith('b').to_numpy()
    c = c.assign(buy_sol=np.where(is_buy, c.sol, 0.0), sell_sol=np.where(is_buy, 0.0, c.sol),
                 is_buy=is_buy, last10=(c.ts_rel > -600).to_numpy())
    g = c.groupby('mint', sort=False)
    F = pd.DataFrame({'c_n': g.size(), 'c_uw': g.wallet.nunique(), 'c_buy_sol': g.buy_sol.sum(),
                      'c_sell_sol': g.sell_sol.sum(), 'c_dur': -g.ts_rel.min()})
    F['c_sell_share'] = safe_div(F.c_sell_sol, F.c_buy_sol + F.c_sell_sol)
    F['c_tpw'] = safe_div(F.c_n, F.c_uw)
    l10 = c[c.last10]
    F['c_last10_buy_share'] = safe_div(l10.groupby('mint').buy_sol.sum().reindex(F.index).fillna(0), F.c_buy_sol)
    F['c_last60_n'] = c[c.ts_rel > -60].groupby('mint').size().reindex(F.index).fillna(0)
    F['c_last60_uw'] = c[c.ts_rel > -60].groupby('mint').wallet.nunique().reindex(F.index).fillna(0)
    wb = c[c.is_buy].groupby(['mint', 'wallet'], sort=False).sol.sum()
    tot = wb.groupby(level=0).sum()
    F['c_top1'] = safe_div(wb.groupby(level=0).max(), tot).reindex(F.index)
    top3 = wb.sort_values(ascending=False).groupby(level=0).head(3).groupby(level=0).sum()
    F['c_top3'] = safe_div(top3, tot).reindex(F.index)
    side = c.groupby(['mint', 'wallet'], sort=False).is_buy.agg(['min', 'max'])
    F['c_roundtrip'] = ((side['min'] == 0) & (side['max'] == 1)).groupby(level=0).mean().reindex(F.index)
    return F


def amm_features(a):
    is_buy = a.direction.astype(str).str.upper().str.startswith('B').to_numpy()
    sol_base = (a.base_token == WSOL).to_numpy()
    res_after = np.where(sol_base, a.pool_base_token_reserves_after, a.pool_quote_token_reserves_after) / 1e9
    res_before = np.where(sol_base, a.pool_base_token_reserves_before, a.pool_quote_token_reserves_before) / 1e9
    tok_before = np.where(sol_base, a.pool_quote_token_reserves_before, a.pool_base_token_reserves_before)
    p_open = res_before * 1e9 / np.where(tok_before > 0, tok_before, np.nan)
    t = a.ts_rel.to_numpy()
    a = a.assign(is_buy=is_buy, buy_sol=np.where(is_buy, a.sol, 0.0), signed=np.where(is_buy, a.sol, -a.sol),
                 res_after=res_after, res_before=res_before, p_open=p_open,
                 lp=np.log(a.new_price.where(a.new_price > 0)),
                 w0=t < 15, w1=(t >= 15) & (t < 30), w2=t >= 30, last10=t >= 50,
                 relay=(a.fee_payer != a.signing_wallet).to_numpy())
    g = a.groupby('mint', sort=False)
    F = pd.DataFrame({'a_n': g.size(), 'a_sol': g.sol.sum(), 'a_uw': g.signing_wallet.nunique(),
                      'a_buy_sol': g.buy_sol.sum(), 'a_net': g.signed.sum(), 'a_relay': g.relay.mean()})
    F['a_tpw'] = safe_div(F.a_n, F.a_uw)
    F['a_buy_share'] = safe_div(F.a_buy_sol, F.a_sol)
    for w in ('w0', 'w1', 'w2'):
        s = a[a[w]].groupby('mint')
        F[f'{w}_sol'] = s.sol.sum().reindex(F.index).fillna(0)
        F[f'{w}_bs'] = safe_div(s.buy_sol.sum().reindex(F.index), F[f'{w}_sol'])
    F['a_mom'] = safe_div(F.w2_sol, F.w0_sol)
    s = a[a.last10].groupby('mint')
    F['l10_n'] = s.size().reindex(F.index).fillna(0)
    F['l10_net'] = s.signed.sum().reindex(F.index).fillna(0)
    F['a_idle'] = 60 - g.ts_rel.max()
    ws = a.groupby(['mint', 'signing_wallet'], sort=False).sol.sum()
    F['a_top1'] = safe_div(ws.groupby(level=0).max(), ws.groupby(level=0).sum()).reindex(F.index)
    buys = a[a.is_buy]
    F['a_buy_max'] = buys.groupby('mint').sol.max().reindex(F.index)
    F['a_whales'] = buys[buys.sol >= 5].groupby('mint').size().reindex(F.index).fillna(0)
    eb = a[a.is_buy & a.w0][['mint', 'signing_wallet']].drop_duplicates()
    sl = a[~a.is_buy][['mint', 'signing_wallet']].drop_duplicates()
    F['a_flip'] = safe_div(eb.merge(sl).groupby('mint').size().reindex(F.index).fillna(0),
                           eb.groupby('mint').size().reindex(F.index))
    k = a.groupby(['mint', 'slot'], sort=False).size()
    F['a_slot_cluster'] = safe_div(k[k >= 2].groupby(level=0).sum().reindex(F.index).fillna(0), F.a_n)
    p0 = g.p_open.first()
    F['a_ret'] = safe_div(g.new_price.last(), p0)
    F['a_runup'] = safe_div(g.new_price.max(), p0)
    F['a_low'] = safe_div(g.new_price.min(), p0)
    F['a_at_high'] = safe_div(g.new_price.last(), g.new_price.max())
    F['a_vol'] = a.assign(d=g.lp.diff()).groupby('mint', sort=False).d.std()
    F['a_depth'] = g.res_after.last()
    F['a_depth_growth'] = safe_div(F.a_depth, g.res_before.first())
    return F


def holder_features(c, a, creator):
    c_buy = c.direction.astype(str).str.lower().str.startswith('b').to_numpy()
    a_buy = a.direction.astype(str).str.upper().str.startswith('B').to_numpy()
    idx = pd.Index(a.mint.unique())
    F = pd.DataFrame(index=idx)
    flows = pd.concat([
        pd.DataFrame({'mint': c.mint.values, 'w': c.wallet.values, 'net': np.where(c_buy, c.tok, -c.tok)}),
        pd.DataFrame({'mint': a.mint.values, 'w': a.signing_wallet.values, 'net': np.where(a_buy, a.tok, -a.tok)})])
    pos = flows.groupby(['mint', 'w'], sort=False).net.sum()
    pos = pos[pos > 1.0]
    srt = pos.sort_values(ascending=False)
    F['h_n'] = pos.groupby(level=0).size().reindex(idx).fillna(0)
    F['h_top1'] = srt.groupby(level=0).head(1).groupby(level=0).sum().reindex(idx).fillna(0) / SUPPLY
    F['h_top5'] = srt.groupby(level=0).head(5).groupby(level=0).sum().reindex(idx).fillna(0) / SUPPLY
    F['h_top20'] = srt.groupby(level=0).head(20).groupby(level=0).sum().reindex(idx).fillna(0) / SUPPLY
    cr = flows.mint.map(creator)
    F['cr_hold'] = flows[flows.w.values == cr.values].groupby('mint').net.sum().reindex(idx).fillna(0) / SUPPLY
    a_is_cr = a.signing_wallet.values == a.mint.map(creator).values
    F['cr_amm_sell_sol'] = pd.Series(np.where(~a_buy & a_is_cr, a.sol, 0.0)).groupby(a.mint.values).sum().reindex(idx).fillna(0)
    lp = np.log(a.new_price.where(a.new_price > 0))
    g = lp.groupby(a.mint.values)
    F['a_maxdd'] = (lp - g.cummax()).groupby(a.mint.values).min().reindex(idx)
    return F


def edge_lists(c, a):
    a_buy = a.direction.astype(str).str.upper().str.startswith('B')
    pool = a[a_buy].groupby(['mint', 'signing_wallet'], as_index=False, sort=False).sol.sum()
    cc = c[(c.ts_rel > -600) & c.direction.astype(str).str.lower().str.startswith('b')]
    curve = (cc.groupby(['mint', 'wallet'], as_index=False, sort=False).sol.sum()
             .rename(columns={'wallet': 'signing_wallet'}))
    return pool, curve


creator = (pd.read_csv(f'{DATA}/pumpfun_token_creation.csv', usecols=['mint', 'creator'])
           .drop_duplicates('mint').set_index('mint').creator)
universe = set(LAB.mint) | set(test.mint)
tapes, E_POOL, E_CURVE = [], [], []
for day in sorted(set(LAB.day) | set(test.day)):
    c = pd.read_parquet(tape_path(day, 'pumpfun_all_swaps'), columns=CURVE_COLS, filters=[('failed', '==', 0)])
    a = pd.read_parquet(tape_path(day, 'pumpswap_all_swaps'), columns=AMM_COLS)
    c = c[(c.ts_rel <= 0) & c.mint.isin(universe)].reset_index(drop=True)
    a = a[a.mint.isin(universe)].reset_index(drop=True)
    tapes.append(amm_features(a).join(curve_features(c), how='left').join(holder_features(c, a, creator), how='left'))
    e1, e2 = edge_lists(c, a)
    E_POOL.append(e1); E_CURVE.append(e2)
    del c, a; gc.collect()
TAPE = pd.concat(tapes).rename_axis('mint').reset_index()
E_POOL, E_CURVE = (pd.concat(x, ignore_index=True) for x in (E_POOL, E_CURVE))
del tapes; gc.collect()
print(f'fitas {TAPE.shape} | {time.time() - T0:.0f}s')

# %% [markdown]
# ## Lançamento

# %%
CRE_COLS = ['mint', 'created_ts', 'name', 'symbol', 'bundle_size', 'bundled_buys', 'bundled_buys_count',
            'dev_balance', 'gas_used', 'amount_of_instructions', 'direct_pf_invocation', 'token_program', 'bundle_structure']
cre = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv', usecols=CRE_COLS).drop_duplicates('mint')
LAUNCH = pd.DataFrame({'mint': cre.mint.values, 'created_ts': cre.created_ts.values})
LAUNCH_NUM = ['bundle_size', 'bundled_buys', 'bundled_buys_count', 'dev_balance', 'gas_used',
              'amount_of_instructions', 'direct_pf_invocation']
for col in LAUNCH_NUM:
    LAUNCH[col] = pd.to_numeric(cre[col], errors='coerce').values
LAUNCH['token2022'] = (~cre.token_program.fillna('').astype(str).str.startswith('Tokenkeg')).astype(int).values
LAUNCH['name_len'] = cre.name.fillna('').astype(str).str.len().values
bs = cre.bundle_structure.fillna('').astype(str)
LAUNCH['bs_ops'] = bs.str.split().str.len().values
amt = bs.apply(lambda s: [int(x) for x in re.findall(r'B\d?:(\d+)', s)])
LAUNCH['bs_amt_sum'] = amt.apply(lambda v: float(np.sum(v)) / 1e6 / SUPPLY if v else 0.0).values
del cre, bs, amt

BASE = pd.concat([LAB[['mint', 'mt', 'max_x', 'final_x', 'day']],
                  test[['mint', 'mt', 'day']].assign(max_x=np.nan, final_x=np.nan)], ignore_index=True)
BASE = BASE.merge(TAPE, on='mint', how='left').merge(LAUNCH, on='mint', how='left')
BASE['age_s'] = BASE.mt - BASE.created_ts
BASE['hour'] = (BASE.mt % 86400) // 3600
BASE = BASE.set_index('mint')
TOKALL = (BASE[['mt', 'max_x', 'final_x', 'day', 'a_sol', 'a_ret']].reset_index()
          .merge(creator.rename('creator').reset_index(), on='mint', how='left'))

# %% [markdown]
# ## Histórico sob a regra de 1 h
#
# Reputação dos compradores do pool e da curva, histórico do criador e regime de mercado. No fim, o teste de
# vazamento: nenhuma feature de histórico de um token antigo pode mudar quando os tokens posteriores somem.

# %%
REP_COLS = ['w_known', 'w_hit_max', 'w_hit_mean', 'w_dead_mean', 'cr_prior', 'cr_prior_hit', 'cr_prior_best',
            'w_hit3_mean', 'w_hit3_sw', 'w_lmx_sw', 'w_known_share', 'w_dead_sw']
RG_COLS = ['rg_hit3_prev', 'rg_lmx_prev', 'rg_mig_6h', 'rg_asol_6h', 'rg_ret_6h', 'rg_mig_24h']
CV_COLS = ['cv_' + c for c in REP_COLS if not c.startswith('cr_')]


def _edge_index(tok, edges):
    e = edges[edges.mint.isin(set(tok.mint))]
    wcodes, wuniq = pd.factorize(e.signing_wallet)
    eid = pd.Series(np.arange(len(tok)), index=tok.mint.values).reindex(e.mint.values).to_numpy()
    order = np.argsort(eid, kind='stable')
    return eid[order], wcodes[order], e.sol.to_numpy()[order], len(wuniq)


def reputation(tok, edges, k=5.0):
    tok = tok.sort_values('mt', kind='stable').reset_index(drop=True)
    mx = tok.max_x.to_numpy(float)
    eid_s, w_s, sol_s, nW = _edge_index(tok, edges)
    bounds = np.searchsorted(eid_s, np.arange(len(tok) + 1))
    ccodes, _ = pd.factorize(tok.creator.fillna('?'))
    nC = int(ccodes.max()) + 1
    appear = np.zeros(nW, np.int32); hit = np.zeros(nW, np.int32); dead = np.zeros(nW, np.int32)
    hit3 = np.zeros(nW, np.int32); slmx = np.zeros(nW, np.float64)
    c_n = np.zeros(nC, np.int32); c_hit = np.zeros(nC, np.int32); c_best = np.full(nC, np.nan)
    mts = tok.mt.to_numpy(); thr = mts - WIN
    out = np.full((len(tok), len(REP_COLS)), np.nan)
    g_n = 0; g_h3 = 0.0; g_lmx = 0.0
    j = 0
    for i in range(len(tok)):
        while j < len(tok) and mts[j] <= thr[i]:                 # só entram tokens já resolvidos
            if not np.isnan(mx[j]):
                w = w_s[bounds[j]:bounds[j + 1]]
                lm = np.log(mx[j])
                appear[w] += 1
                if mx[j] >= k: hit[w] += 1
                if mx[j] >= 3: hit3[w] += 1
                if mx[j] < 1.2: dead[w] += 1
                slmx[w] += lm
                g_n += 1; g_h3 += mx[j] >= 3; g_lmx += lm
                cc = ccodes[j]; c_n[cc] += 1; c_hit[cc] += mx[j] >= k
                c_best[cc] = lm if np.isnan(c_best[cc]) else max(c_best[cc], lm)
            j += 1
        cc = ccodes[i]
        out[i, 4:7] = (c_n[cc], c_hit[cc], c_best[cc])
        w = w_s[bounds[i]:bounds[i + 1]]; sol = sol_s[bounds[i]:bounds[i + 1]]
        if len(w) == 0:
            continue
        ap = appear[w]; known = ap >= 3
        if not known.any():
            out[i, :4] = (0, 0, 0, np.nan)
        else:
            rate = hit[w][known] / ap[known]
            out[i, :4] = (known.sum(), rate.max(), rate.mean(), (dead[w][known] / ap[known]).mean())
        if g_n > 50:
            p3 = g_h3 / g_n; plm = g_lmx / g_n; a0 = 5.0
            r3 = (hit3[w] + a0 * p3) / (ap + a0)
            rl = (slmx[w] + a0 * plm) / (ap + a0)
            rd = (dead[w] + a0 * 0.3) / (ap + a0)
            sw = sol / max(sol.sum(), 1e-9)
            out[i, 7:] = (r3[known].mean() if known.any() else np.nan, float((r3 * sw).sum()) - p3,
                          float((rl * sw).sum()) - plm, float(sw[known].sum()), float((rd * sw).sum()))
    R = pd.DataFrame(out, columns=REP_COLS)
    R['mint'] = tok.mint.values
    return R


def regime(T):
    T = T.sort_values('mt', kind='stable').reset_index(drop=True)
    mt = T.mt.to_numpy()
    ds = (mt // 86400) * 86400
    lab = T.max_x.notna().to_numpy()
    h3 = np.where(lab, T.max_x.fillna(0).to_numpy() >= 3, 0).astype(float)
    lm = np.where(lab, np.log(T.max_x.fillna(1).to_numpy()), 0.0)
    cs = lambda v: np.concatenate([[0.0], np.cumsum(v)])
    C_lab, C_h3, C_lm, C_one = cs(lab.astype(float)), cs(h3), cs(lm), cs(np.ones(len(T)))
    C_sol = cs(np.log1p(T.a_sol.fillna(0).to_numpy()))
    C_ret = cs(np.log(T.a_ret.clip(lower=1e-6).fillna(1).to_numpy()))
    hiL = np.searchsorted(mt, ds - EMBARGO, side='right')
    loL = np.searchsorted(mt, ds - EMBARGO - 24 * 3600, side='left')
    n_lab = C_lab[hiL] - C_lab[loL]
    R = pd.DataFrame({'mint': T.mint.values})
    R['rg_hit3_prev'] = np.where(n_lab > 20, (C_h3[hiL] - C_h3[loL]) / np.maximum(n_lab, 1), np.nan)
    R['rg_lmx_prev'] = np.where(n_lab > 20, (C_lm[hiL] - C_lm[loL]) / np.maximum(n_lab, 1), np.nan)
    hi = np.searchsorted(mt, mt - WIN, side='right')
    lo24 = np.searchsorted(mt, mt - WIN - 24 * 3600, side='left')
    lo6 = np.searchsorted(mt, mt - WIN - 6 * 3600, side='left')
    n6 = C_one[hi] - C_one[lo6]
    R['rg_mig_6h'] = n6
    R['rg_asol_6h'] = np.where(n6 > 0, (C_sol[hi] - C_sol[lo6]) / np.maximum(n6, 1), np.nan)
    R['rg_ret_6h'] = np.where(n6 > 0, (C_ret[hi] - C_ret[lo6]) / np.maximum(n6, 1), np.nan)
    R['rg_mig_24h'] = C_one[hi] - C_one[lo24]
    return R


def history(T):
    rep = reputation(T, E_POOL)
    cv = reputation(T, E_CURVE)[['mint'] + [c for c in REP_COLS if not c.startswith('cr_')]]
    cv.columns = ['mint'] + CV_COLS
    return rep.merge(regime(T), on='mint', how='left').merge(cv, on='mint', how='left')


def fold_tokens(day):
    """O que um dia de teste vê: tudo até 2 h antes do início (com rótulo) e o próprio dia (sem rótulo)."""
    ds = int(pd.Timestamp(day, tz='UTC').timestamp())
    keep = (TOKALL.mt <= ds - EMBARGO) | ((TOKALL.mt >= ds) & (TOKALL.mt < ds + 86400))
    T = TOKALL[keep].copy()
    T.loc[T.mt > ds - EMBARGO, 'max_x'] = np.nan
    return T


def table(T):
    H = history(T).set_index('mint')
    return BASE.join(H, how='inner').reset_index().sort_values('mt', kind='stable').reset_index(drop=True)


_cut = float(LAB.mt.quantile(0.8))
_a = history(TOKALL).set_index('mint')
_b = history(TOKALL[TOKALL.mt <= _cut]).set_index('mint')
_moved = float((_a.loc[_b.index].fillna(-9) - _b.fillna(-9)).abs().to_numpy().max())
print(f'teste de vazamento: {_moved} | {time.time() - T0:.0f}s')
assert _moved == 0.0
del _a, _b

FEATURES = ([c for c in TAPE.columns if c != 'mint'] + LAUNCH_NUM +
            ['token2022', 'name_len', 'bs_ops', 'bs_amt_sum', 'age_s', 'hour'] + REP_COLS + RG_COLS + CV_COLS)
print(f'{len(FEATURES)} features')
