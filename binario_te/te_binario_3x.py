"""Target encoding no classificador binário "bate 3x?" (90 features + colunas TE), contra placebos.

Categóricas e ordinais: TE por valor. Densas aproximadamente normais (|assimetria| <= 0,5 e |curtose em
excesso| <= 1 no treino da janela 1): 5 quantis. Demais: 5 faixas iguais entre p1 e p99. NaN é categoria
própria. Cortes e médias usam só o treino da janela. Placebo: a mesma feature com as categorias embaralhadas.

Uso: te_binario_3x.py PACOTE RODADA_NPZ SAIDA JANELAS THREADS
"""
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'binario_3x'))
import fe_binario_3x as base

warnings.filterwarnings('ignore')
N_PLACEBO, N_PLACEBO_GRUPO, SUAVIZACAO = 40, 5, 100.
CATEGORICAS = ['token2022', 'direct_pf_invocation', 'hour', 'bundle_size', 'amount_of_instructions', 'a_idle',
               'name_len', 'bundled_buys_count', 'cr_prior_hit', 'bs_ops', 'a_whales', 'cr_prior']


def janela_limpa(arquivo):
    """Janela 5: treino até 2 h antes de 20/11, teste de 20 a 27/11."""
    r = np.load(arquivo, allow_pickle=False)
    inicio = int(pd.Timestamp('2026-11-20', tz='UTC').timestamp())
    x = np.where(np.isfinite(r['x'][:, :90]), r['x'][:, :90], np.nan).astype(np.float32)
    y = (r['y'] >= 3).astype(int)
    treino, teste = r['mt'] <= inicio - 7200, r['mt'] >= inicio
    return x[treino], y[treino], x[teste], y[teste]


def classificar(nome, v):
    if nome in CATEGORICAS:
        return 'categoria', 0., 0.
    v = v[np.isfinite(v)].astype(np.float64)
    a, k = float(skew(v)), float(kurtosis(v))
    return ('normal' if abs(a) <= .5 and abs(k) <= 1 else 'faixas'), a, k


def categorias(treino, teste, tipo):
    """Códigos inteiros de treino e teste; 0 = NaN. Valor inédito no teste vira uma categoria própria."""
    treino, teste = treino.astype(np.float64), teste.astype(np.float64)
    ok = treino[np.isfinite(treino)]
    if tipo == 'categoria':
        cortes = np.unique(ok)
    elif tipo == 'normal':
        cortes = np.unique(np.quantile(ok, [.2, .4, .6, .8]))
    else:
        cortes = np.unique(np.linspace(np.quantile(ok, .01), np.quantile(ok, .99), 6)[1:-1])

    def codigo(v):
        finito = np.isfinite(v)
        c = np.searchsorted(cortes, np.where(finito, v, 0))
        if tipo == 'categoria':
            c = np.where(np.isin(v, cortes), c, len(cortes))
        return np.where(finito, c, -1).astype(int) + 1
    return codigo(treino), codigo(teste)


def target_encoding(treino, teste, y):
    k = max(treino.max(), teste.max()) + 1

    def medias(c, alvo):
        n, s = np.bincount(c, minlength=k), np.bincount(c, weights=alvo, minlength=k)
        return (s + SUAVIZACAO * alvo.mean()) / (n + SUAVIZACAO)
    out = np.empty(len(y))
    for a, b in KFold(5, shuffle=True, random_state=42).split(y):
        out[b] = medias(treino[a], y[a])[treino[b]]
    return out.astype(np.float32), medias(treino, y)[teste].astype(np.float32)


def embaralhar(c, seed, j):
    r = np.random.default_rng([seed, j])
    return r.permutation(c[0]), r.permutation(c[1])


def ajustar(dados, params, cols=()):
    X, y, V, yv = dados
    if cols:
        X = np.column_stack([X] + [c[0] for c in cols])
        V = np.column_stack([V] + [c[1] for c in cols])
    p = lgb.LGBMClassifier(**params, random_state=0).fit(X, y).predict_proba(V)[:, 1]
    return float(average_precision_score(yv, p)), float(roc_auc_score(yv, p))


def montar_tarefas(nomes, tipos):
    """(tipo, nome, features codificadas, seed do embaralhamento; 0 = sem embaralhar)"""
    ordem = np.random.default_rng(7).permutation(len(nomes))
    grupos = {'grupo categorias (12)': CATEGORICAS,
              'grupo normais': [n for n in nomes if tipos[n][0] == 'normal'],
              'grupo faixas': [n for n in nomes if tipos[n][0] == 'faixas'],
              'grupo todas (90)': nomes}
    tarefas = [('real', n, [n], 0) for n in nomes]
    for i in range(N_PLACEBO):
        nome = nomes[ordem[i]]
        tarefas.append(('placebo', f'pl_{i:02d} {nome}', [nome], 1000 + i))
    for grupo, lista in grupos.items():
        tarefas.append(('grupo', grupo, lista, 0))
        tarefas += [('placebo_grupo', f'{grupo} pl{i}', lista, 5000 + 10 * i) for i in range(N_PLACEBO_GRUPO)]
    return tarefas


def principal():
    pacote, rodada, saida, janelas, threads = sys.argv[1:]
    saida, janelas = Path(saida), [int(j) for j in janelas.split(',')]
    saida.mkdir(parents=True, exist_ok=True)
    params = dict(base.PARAMS, n_jobs=int(threads))
    nomes, dados = base.carregar(pacote)
    dados[5] = janela_limpa(rodada)
    tipos = {n: classificar(n, dados[1][0][:, i]) for i, n in enumerate(nomes)}
    (saida / 'tipos.json').write_text(
        json.dumps({n: dict(tipo=t, assimetria=a, curtose=k) for n, (t, a, k) in tipos.items()}, indent=0))
    tarefas = montar_tarefas(nomes, tipos)

    arquivo = saida / f'res_{"_".join(map(str, janelas))}.jsonl'
    feito = set()
    if arquivo.exists():
        feito = {(r['nome'], r['j']) for r in map(json.loads, arquivo.open(encoding='utf-8'))}
    t0 = time.time()
    with arquivo.open('a', encoding='utf-8') as f:
        def gravar(nome, tipo, j, nota, ref):
            if (nome, j) not in feito:
                f.write(json.dumps(dict(nome=nome, tipo=tipo, j=j, ap=nota[0], auc=nota[1],
                                        d_ap=nota[0] - ref[0], d_auc=nota[1] - ref[1])) + '\n')
                f.flush()

        for j in janelas:
            X, y, V, _ = dados[j]
            ref = ajustar(dados[j], params)
            print(f'J{j} baseline AP {ref[0]:.4f} AUC {ref[1]:.4f} | treino {len(X)} teste {len(V)}', flush=True)
            gravar('baseline', 'baseline', j, ref, ref)
            cod = {n: categorias(X[:, i], V[:, i], tipos[n][0]) for i, n in enumerate(nomes)}
            for i, (tipo, nome, lista, seed) in enumerate(tarefas):
                if (nome, j) in feito:
                    continue
                cols = [target_encoding(*(embaralhar(cod[n], seed + q, j) if seed else cod[n]), y)
                        for q, n in enumerate(lista)]
                gravar(nome, tipo, j, ajustar(dados[j], params, cols), ref)
                if i % 30 == 0:
                    print(f'  J{j} {i + 1}/{len(tarefas)} | {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    principal()
