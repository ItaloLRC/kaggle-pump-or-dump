# %% [markdown]
# ## Modelo final
#
# LightGBM multiclasse (EV de cada take-profit) combinado com um CatBoost que prevê o pico, sobre as 90
# features da base e 7 derivadas.

# %%
import catboost as cat

TPS = np.array([3., 4., 5., 7., 10.])
SEEDS = (0, 1)
BETA, ALPHA = .43, 1.10                  # peso do EV na mistura e score mínimo de compra
CAT_PARAMS = dict(iterations=260, depth=3, learning_rate=.045, l2_leaf_reg=10., subsample=.7, rsm=.5,
                  loss_function='RMSE', bootstrap_type='Bernoulli', thread_count=4, verbose=False,
                  allow_writing_files=False)


def ratio(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=ok)


def model_input(d):
    b = d[FEATURES].astype(np.float32)
    with np.errstate(divide='ignore', invalid='ignore'):
        price_range = np.log(b.a_runup) - np.log(b.a_low)
        ret_over_range = ratio(np.log(b.a_ret), price_range)
    X = np.column_stack([
        b,
        b.w2_sol * b.w2_bs / 30 - b.w0_sol * b.w0_bs / 15,         # mudança no ritmo de compras do pool
        ratio(b.a_net, b.a_uw),                                    # SOL líquido por carteira no pool
        ret_over_range,                                            # retorno sobre a faixa de preço
        ratio(b.bundled_buys_count, b.bundled_buys),               # compras do bundle por quantidade
        d.c_top3 - d.c_top1,                                       # fatia do 2º e 3º compradores da curva
        ratio(b.gas_used, b.amount_of_instructions),               # gas por instrução
        ratio(b.c_buy_sol - b.c_sell_sol, b.c_dur),                # SOL líquido por segundo na curva
    ]).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X


def tail_probability(X, peak, Z):
    """P(max_x >= TP) para cada TP: massa das faixas do multiclasse a partir do piso."""
    cls = np.digitize(peak, np.r_[2., TPS])
    P = []
    for s in SEEDS:
        p = lgb.LGBMClassifier(objective='multiclass', random_state=s, **LGB_PARAMS).fit(X, cls).predict_proba(Z)
        P.append(p / p.sum(axis=1, keepdims=True))
    return np.mean(P, axis=0)[:, ::-1].cumsum(axis=1)[:, ::-1][:, 2:]


def predicted_peak(X, peak, Z):
    P = [cat.CatBoostRegressor(random_seed=s, **CAT_PARAMS).fit(X, peak).predict(Z) for s in SEEDS]
    return np.maximum(np.mean(P, axis=0), 0.)

# %% [markdown]
# ## Decisão e submissão

# %%
cutoff = int(test.mt.min()) // 86400 * 86400 - EMBARGO
is_test = TOKALL.mint.isin(test.mint)
assert not (is_test & (TOKALL.mt <= cutoff)).any()
tokens = TOKALL[(TOKALL.mt <= cutoff) | is_test].copy()
tokens.loc[tokens.mint.isin(test.mint), ['max_x', 'final_x']] = np.nan
T = table(tokens)
tr = T[T.mt <= cutoff].dropna(subset=['max_x', 'final_x'])
te = T.set_index('mint').loc[test.mint].reset_index()

X, Z = model_input(tr), model_input(te)
peak, close = tr.max_x.to_numpy(float), tr.final_x.to_numpy(float)
miss = np.maximum(close - 1.3, -1.)
h = np.array([miss[peak < t].mean() for t in TPS])     # resultado médio de quem não atingiu o TP
p = tail_probability(X, peak, Z)
ev = p * (TPS - 1.3) + (1 - p) * h
best = ev.argmax(axis=1)
pred = predicted_peak(X, peak, Z)

score = BETA * ev.max(axis=1) + (1 - BETA) * (pred - 1.30)
tp = np.clip(BETA * TPS[best] + (1 - BETA) * pred, 3., np.r_[TPS[1:], 100.][best])
tp = np.where(score >= ALPHA, tp, 0.)

sample = pd.read_csv(f'{DATA}/sample_submission.csv')
sub = sample.assign(tp=sample.mint.map(pd.Series(tp, index=te.mint)))
assert set(sub.mint) == set(test.mint) and (sub.tp.eq(0) | sub.tp.between(3, 100)).all()
sub.to_csv('submission.csv', index=False)
print(f'treino {len(tr)} | teste {len(te)} | {int((tp > 0).sum())} compras | {time.time() - T0:.0f}s')
