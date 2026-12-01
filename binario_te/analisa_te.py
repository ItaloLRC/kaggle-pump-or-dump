"""Ranking das features com target encoding, em desvios (z) contra os placebos. Uso: analisa_te.py PASTA"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

JANELAS = (1, 2, 3, 4, 5)
ETAPAS = {'sel': (2, 4), 'conf': (1, 3), 'limpa': (5,), 'todas5': JANELAS}

pasta = Path(sys.argv[1])
tipos = json.loads((pasta / 'tipos.json').read_text())
ganhos = {}
for arquivo in sorted(pasta.glob('res_*.jsonl')):
    for r in map(json.loads, arquivo.open(encoding='utf-8')):
        ganhos.setdefault(r['tipo'], {}).setdefault(r['nome'], {})[r['j']] = r['d_ap']
assert all(set(v) == set(JANELAS) for g in ganhos.values() for v in g.values()), 'há resultados incompletos'
real, placebo = ganhos['real'], ganhos['placebo']


def media(v, janelas):
    return float(np.mean([v[j] for j in janelas]))


def z_contra(valores, controles, janelas):
    p = [media(v, janelas) for v in controles]
    return (media(valores, janelas) - np.mean(p)) / max(np.std(p, ddof=1), 1e-9)


Z = {etapa: {n: z_contra(v, placebo.values(), js) for n, v in real.items()} for etapa, js in ETAPAS.items()}
ordem = sorted(real, key=lambda n: -Z['sel'][n])

for etapa in ETAPAS:
    z = np.array(list(Z[etapa].values()))
    print(f'{etapa}: z >= 2 em {(z >= 2).sum()} de {len(z)} | z >= 3 em {(z >= 3).sum()}')
for a, b in (('sel', 'conf'), ('sel', 'limpa'), ('conf', 'limpa')):
    r = spearmanr([Z[a][n] for n in real], [Z[b][n] for n in real])[0]
    print(f'correlação do z, {a} x {b}: {r:.3f}')
print('12 melhores na seleção (z em sel, conf, limpa, todas5):')
for n in ordem[:12]:
    print(f'  {n:24s} {tipos[n]["tipo"]:9s} ' + ' '.join(f'{Z[e][n]:+.2f}' for e in ETAPAS))
print('grupos (z em sel, conf, limpa, todas5):')
for nome, v in ganhos['grupo'].items():
    controles = [u for n, u in ganhos['placebo_grupo'].items() if n.startswith(nome + ' pl')]
    print(f'  {nome:24s} ' + ' '.join(f'{z_contra(v, controles, js):+.1f}' for js in ETAPAS.values()))

with (pasta / 'ranking_te.csv').open('w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f, delimiter=';')
    w.writerow(['feature', 'tipo', 'assimetria', 'curtose', 'z_sel_J2J4', 'z_conf_J1J3', 'z_limpa_20a27',
                'z_5janelas', *[f'd_ap_J{j}' for j in JANELAS], 'positivas'])
    for n in ordem:
        t, d = tipos[n], [real[n][j] for j in JANELAS]
        w.writerow([n, t['tipo'], round(t['assimetria'], 2), round(t['curtose'], 2),
                    *[round(Z[e][n], 2) for e in ETAPAS], *[round(v, 5) for v in d], sum(v > 0 for v in d)])
