# %% [markdown]
# ## Modelos e regra de decisão
#
# Três formas de estimar `P(max_x >= k)`: binários separados (`sep`), cadeia de hazard (`haz`) e multiclasse
# por faixas (`mc`). O modelo usado é a média das três, não crescente em `k`.
#
# `EV(k) = P(k)(k - 1,3) + (1 - P(k)) h_k`, com `h_k` igual ao resultado médio de quem não atingiu `k` nos
# últimos cinco dias de treino. Compra no `k` de maior EV, se ele passar da margem.

# %%
COST = 0.3
LEVELS = (3.0, 4.0, 5.0, 7.0, 10.0)
CUTS = (2.0,) + LEVELS
MARGIN = 0.20
HOLD = 5                                 # dias recentes usados em h_k
SEEDS = (0, 1, 2)


def pnl(tp, max_x, final_x):
    hit = (max_x >= tp) & (tp > 0)
    held = np.maximum(final_x - 1 - COST, -1.0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - COST, held))


def xy(trn, val):
    return (trn[FEATURES].to_numpy(float), val[FEATURES].to_numpy(float), trn.max_x.to_numpy())


def fit_binary(X, y, Xv):
    if min(y.sum(), len(y) - y.sum()) < 5:
        return np.full(len(Xv), y.mean() if len(y) else 0.0)
    return np.mean([lgb.LGBMClassifier(random_state=s, **LGB_PARAMS).fit(X, y).predict_proba(Xv)[:, 1]
                    for s in SEEDS], axis=0)


def predict_sep(trn, val):
    X, Xv, mx = xy(trn, val)
    P = np.column_stack([fit_binary(X, (mx >= k).astype(int), Xv) for k in LEVELS])
    return np.minimum.accumulate(P, axis=1)


def predict_haz(trn, val):
    """P(>=k) = produto das condicionais P(>=2), P(>=3 | >=2), ..."""
    X, Xv, mx = xy(trn, val)
    steps = []
    for low, high in zip((-np.inf,) + CUTS, CUTS):
        m = mx >= low
        steps.append(fit_binary(X[m], (mx[m] >= high).astype(int), Xv))
    return np.cumprod(steps, axis=0)[1:].T


def predict_mc(trn, val):
    """Multiclasse sobre as faixas de pico; P(>=k) = soma das faixas a partir de k."""
    X, Xv, mx = xy(trn, val)
    cls = np.digitize(mx, CUTS)
    Q = np.zeros((len(Xv), len(CUTS) + 1))
    Q[:, np.unique(cls)] = np.mean([lgb.LGBMClassifier(random_state=s, **LGB_PARAMS).fit(X, cls).predict_proba(Xv)
                                    for s in SEEDS], axis=0)
    return np.column_stack([Q[:, j:].sum(axis=1) for j in range(2, len(CUTS) + 1)])


MODELS = {'sep': predict_sep, 'haz': predict_haz, 'mc': predict_mc}


def predict_all(trn, val):
    P = {name: f(trn, val) for name, f in MODELS.items()}
    P['mean'] = np.minimum.accumulate(np.mean(list(P.values()), axis=0), axis=1)
    return P


def held_payoff(trn):
    recent = trn[trn.day >= sorted(trn.day.unique())[-HOLD]]
    return np.array([np.maximum(recent[recent.max_x < k].final_x - 1 - COST, -1.0).mean() for k in LEVELS])


def decide(P, h, margin=MARGIN):
    lv = np.array(LEVELS)
    ev = P * (lv - 1 - COST) + (1 - P) * h
    return np.where(ev.max(axis=1) > margin, lv[ev.argmax(axis=1)], 0.0)

# %% [markdown]
# ## Walk-forward
#
# Para cada dia: refaz as features de histórico como o dia de teste as veria, treina com tokens de até 2 h
# antes do início do dia e pontua com a regra exata de PnL. `RESEARCH = True` roda 58 dias, compara os
# modelos e grava as previsões em `folds.pkl`.

# %%
RESEARCH = False


def fold_predict(day):
    ds = int(pd.Timestamp(day, tz='UTC').timestamp())
    T = table(fold_tokens(day))
    val = T[T.day == day].reset_index(drop=True)
    trn = T[(T.mt <= ds - EMBARGO) & T.max_x.notna()]
    return predict_all(trn, val), held_payoff(trn), val.max_x.to_numpy(), val.final_x.to_numpy()


def score(folds, margin=MARGIN, model='mean'):
    rows = []
    for day, (P, h, mx, fx) in folds.items():
        tp = decide(P[model], h, margin)
        b = tp > 0
        rows.append(dict(day=day, tokens=len(mx), taken=int(b.sum()), hits=int((mx[b] >= tp[b]).sum()),
                         pnl=round(float(pnl(tp, mx, fx).sum()), 2)))
    return pd.DataFrame(rows)


def log_loss_by_level(folds, model):
    P = np.clip(np.vstack([f[0][model] for f in folds.values()]), 1e-6, 1 - 1e-6)
    hit = np.concatenate([f[2] for f in folds.values()])[:, None] >= np.array(LEVELS)
    return -np.where(hit, np.log(P), np.log(1 - P)).mean(axis=0)


days = sorted(LAB.day.unique())[-58:] if RESEARCH else sorted(train.day.unique())[-7:]
FOLDS = {}
for day in days:
    FOLDS[day] = fold_predict(day)
    print(f'{day} | {time.time() - T0:.0f}s', flush=True)
if RESEARCH:
    pd.to_pickle({'levels': LEVELS, 'folds': FOLDS}, 'folds.pkl')
    for model in (*MODELS, 'mean'):
        print(model, 'log loss por nível:', np.round(log_loss_by_level(FOLDS, model), 4))
        for margin in (0.1, 0.2, 0.3, 0.5, 0.8):
            s = score(FOLDS, margin, model)
            print(f'  margem {margin}: PnL {s.pnl.sum():+.2f} | {s.taken.sum()} compras, {s.hits.sum()} acertos')
WF = score({d: FOLDS[d] for d in days[-7:]})
print(WF.to_string(index=False))

# %% [markdown]
# ## Submissão

# %%
test_days = sorted(test.day.unique())
T = table(fold_tokens(test_days[0]) if len(test_days) == 1 else TOKALL)
trn = T[T.max_x.notna()]
TE = test[['mint']].merge(T, on='mint', how='left')
tp = decide(predict_all(trn, TE)['mean'], held_payoff(trn))
assert test.mint.is_unique and (np.isin(tp, (0.0,) + LEVELS)).all()
pd.DataFrame({'mint': test.mint, 'tp': tp}).to_csv('submission.csv', index=False)
print(f'submission.csv: {len(test)} linhas, {(tp > 0).sum()} compras | {time.time() - T0:.0f}s')
