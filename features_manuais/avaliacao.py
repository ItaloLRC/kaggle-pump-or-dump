# Avaliação: 4 janelas, 4 seeds, log loss pareado contra as 90 colunas e 8 placebos. W5 = dias inéditos.
import json

P_MC = dict(LGB_PARAMS, objective='multiclass', n_jobs=os.cpu_count())
SEEDS_FE = (0, 1, 2, 3)
LIM = 38000                              # segundos (~10,5 h): grava o que tiver e para
TPS = np.array([3., 4., 5., 7., 10.])
CORTES = np.r_[2., TPS]


def ep(s):
    return int(pd.Timestamp(s, tz='UTC').timestamp())


JAN = {1: (ep('2026-10-20'), ep('2026-10-27')), 2: (ep('2026-10-27'), ep('2026-11-03')),
       3: (ep('2026-11-03'), 1793877694), 4: (1793877694, ep('2026-11-20')),
       5: (ep('2026-11-20'), ep('2026-12-31'))}
H_ALL = BASE.join(history(TOKALL).set_index('mint'), how='inner').reset_index()
H_ALL = H_ALL.merge(NEW, on='mint', how='left').sort_values('mt', kind='stable').reset_index(drop=True)
rng = np.random.default_rng(123)
PLACEBO = [f'placebo_{i}' for i in range(8)]
FALSO = pd.DataFrame({'mint': BASE.index.values, **{p: rng.normal(size=len(BASE)) for p in PLACEBO}})


def janela(w):
    # cada dia é avaliado com o que ele veria: rótulos até 2 h antes do início
    ini, fim = JAN[w]
    tr = H_ALL[(H_ALL.mt <= ini - EMBARGO) & H_ALL.max_x.notna()]
    sel = (H_ALL.mt >= ini) & (H_ALL.mt < fim) & H_ALL.max_x.notna()
    dias = sorted(H_ALL.day[sel].unique())
    va = []
    for d in dias:
        t = table(fold_tokens(d))
        va.append(t[(t.day == d) & t.mt.between(ini, fim - 1)])
    va = pd.concat(va, ignore_index=True).drop(columns=['max_x', 'final_x'])
    va = va.merge(LAB[['mint', 'max_x', 'final_x']], on='mint').merge(NEW, on='mint', how='left')
    tr, va = tr.merge(FALSO, on='mint'), va.merge(FALSO, on='mint')
    print(f'janela {w}: treino {len(tr)} | teste {len(va)} | {len(dias)} dias ({dias[0]}..{dias[-1]}) '
          f'| {time.time() - T0:.0f}s', flush=True)
    return tr, va


def usar(d, cols):
    x = d[cols].astype(float).to_numpy(dtype=np.float32, copy=True)
    x[~np.isfinite(x)] = np.nan
    return x


def avaliar(w, cols):
    tr, va = DADOS[w]
    y, yv = np.digitize(tr.max_x, CORTES), np.digitize(va.max_x, CORTES)
    X, V = usar(tr, cols), usar(va, cols)
    P = []
    for s in SEEDS_FE:
        m = lgb.LGBMClassifier(**P_MC, random_state=s).fit(X, y)
        q = np.zeros((len(V), 7))
        q[:, m.classes_] = m.predict_proba(V)
        P.append(q)
    P = np.mean(P, axis=0)
    P /= P.sum(axis=1, keepdims=True)
    perda = -np.log(np.clip(P[np.arange(len(P)), yv], 1e-6, 1))
    cauda = P[:, ::-1].cumsum(axis=1)[:, ::-1][:, 2:]
    p3 = np.clip(cauda[:, 0], 1e-6, 1 - 1e-6)
    b3 = va.max_x.to_numpy() >= 3
    ll3 = -np.mean(np.where(b3, np.log(p3), np.log(1 - p3)))
    tc = np.maximum(tr.final_x.to_numpy() - 1.3, -1.)
    mx = tr.max_x.to_numpy()
    fb = np.array([tc[mx < t].mean() for t in TPS])
    ev = cauda * (TPS - 1.3) + (1 - cauda) * fb
    j = ev.argmax(axis=1)
    tp = TPS[j]
    buy = ev[np.arange(len(j)), j] >= 0
    hit = va.max_x.to_numpy() >= tp
    pay = np.where(hit, tp - 1.3, np.maximum(va.final_x.to_numpy() - 1.3, -1.))
    return perda, dict(logloss=perda.mean(), ll3=ll3, pnl=float(pay[buy].sum()),
                       compras=int(buy.sum()), tps=int((buy & hit).sum()))


LINHAS, PERDA0 = [], {}


def rodar(nome, tipo, extra, janelas=(1, 2, 3, 4)):
    for w in janelas:
        if w not in DADOS:
            continue
        if time.time() - T0 > LIM:
            print('limite de tempo', nome, w)
            return
        perda, m = avaliar(w, FEATURES + extra)
        if tipo == 'base':
            PERDA0[w] = (perda, m)
        b0, mb = PERDA0[w]
        d = b0 - perda                                        # > 0: melhor que o baseline
        LINHAS.append(dict(config=nome, tipo=tipo, janela=w, n=len(d), **m, d_logloss=d.mean(),
                           z=d.mean() / (d.std() / np.sqrt(len(d)) + 1e-12), d_ll3=mb['ll3'] - m['ll3'],
                           d_pnl=m['pnl'] - mb['pnl']))
    pd.DataFrame(LINHAS).to_csv('fe_manual_resultados.csv', index=False)
    print(f'{nome:24s} ' + ' '.join(f"W{r['janela']}:{r['d_logloss'] * 1e4:+.1f}/{r['d_pnl']:+.1f}"
                                    for r in LINHAS if r['config'] == nome) + f' | {time.time() - T0:.0f}s', flush=True)


DADOS = {w: janela(w) for w in (1, 2, 3, 4)}
tem5 = int(((H_ALL.mt >= JAN[5][0]) & H_ALL.max_x.notna()).sum())
if tem5 > 100:
    DADOS[5] = janela(5)
print('dias inéditos (W5):', tem5, 'moedas')
print('cobertura das novas (%):', (H_ALL[NOVAS].notna().mean() * 100).round(1).to_dict())
print('(abaixo: d_logloss x 1e4 / d_PnL por janela; positivo = melhor que as 90 colunas)')
rodar('base90', 'base', [], (1, 2, 3, 4, 5))
print(pd.DataFrame(LINHAS)[['janela', 'n', 'logloss', 'll3', 'pnl', 'compras', 'tps']].to_string(index=False))
for p in PLACEBO:
    rodar(p, 'placebo', [p])
for f in NOVAS:
    rodar(f, 'feature', [f])
for k, v in FAMILIAS.items():
    rodar('fam_' + k, 'familia', v)
rodar('todas', 'todas', NOVAS)

R = pd.DataFrame(LINHAS)
R4 = R[R.janela <= 4]
S = []
for (nome, tipo), d in R4.groupby(['config', 'tipo']):
    S.append(dict(config=nome, tipo=tipo, janelas=len(d), d_logloss=float(np.average(d.d_logloss, weights=d.n)),
                  pos=int((d.d_logloss > 0).sum()), d_pnl=float(d.d_pnl.sum()), d_ll3=float(d.d_ll3.mean())))
S = pd.DataFrame(S)
piso = float(S.loc[S.tipo == 'placebo', 'd_logloss'].max())
S['aprovada'] = (S.tipo == 'feature') & (S.janelas == 4) & (S.pos >= 3) & (S.d_logloss > max(piso, 0))
S = S.sort_values('d_logloss', ascending=False)
S.to_csv('fe_manual_resumo.csv', index=False)
print(f'\nmelhor placebo (piso do ruído): {piso * 1e4:.2f} e-4')
print(S.assign(d_logloss=S.d_logloss * 1e4).to_string(index=False))
boas = S.loc[S.aprovada, 'config'].tolist()
print('\naprovadas em W1-W4 (sem usar a W5):', boas)
if 5 in DADOS:
    if boas:
        rodar('w5_aprovadas_juntas', 'conjunto', boas, (5,))
        for f in boas:
            rodar('w5_' + f, 'w5', [f], (5,))
    rodar('w5_todas', 'todas', NOVAS, (5,))
    rodar('w5_placebo', 'placebo', PLACEBO[:1], (5,))
with open('fe_manual_aprovadas.json', 'w') as fh:
    json.dump({'aprovadas': boas, 'piso': piso}, fh)
print(f'fim | {time.time() - T0:.0f}s')
