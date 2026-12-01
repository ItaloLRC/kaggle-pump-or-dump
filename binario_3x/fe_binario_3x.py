"""Busca de features no classificador binário "bate 3x?" (LightGBM, 90 features). Retomável por SQLite.

Nota: AP (precisão média) para max_x >= 3. Cada receita acrescenta uma coluna às 90.
Fase 1: janelas 2 e 4, 1 seed, todas as receitas (ordem embaralhada) e 40 placebos.
Fase 2: receitas com z >= Z_MIN contra os placebos na fase 1, nas janelas 1 e 3 (não usadas na escolha).
Fase 3: as que continuam com z >= Z_MIN na média das 4 janelas, com 8 seeds e 20 placebos.

Uso: fe_binario_3x.py DADOS SAIDA [COPIA] [--parte i/n] [--max-horas H] [--ate-fase K] [--importar DB ...]
"""
import argparse, csv, hashlib, json, os, shutil, sqlite3, sys, time, warnings
from io import BytesIO
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings('ignore', message='X does not have valid feature names')
PARAMS = dict(objective='binary', n_estimators=600, learning_rate=.02, num_leaves=7, min_child_samples=150,
              subsample=.7, subsample_freq=1, colsample_bytree=.3, reg_lambda=10, verbosity=-1,
              n_jobs=os.cpu_count())
OPS = {'mul': '*', 'sub': '-', 'div': '/'}
N_PLACEBO = 40
Z_MIN = 2.0                           # desvios acima da média dos placebos para passar de fase
PLACEBOS_F3 = 20
CFG = dict(protocolo='binario-3x-v1', base=90, alvo='max_x>=3', params={k: v for k, v in PARAMS.items() if k != 'n_jobs'},
           janelas1=[2, 4], janelas2=[1, 3], seed1=0, seeds3=8, fila='embaralhada-42', placebos=N_PLACEBO)
PACOTE = 'f89e02c5c2a298bc4befdd66ed94ab23e650fd839ab556dc60da9476aaab0a97'


def carregar(zip_dados):
    bruto = Path(zip_dados).read_bytes()
    assert hashlib.sha256(bruto).hexdigest() == PACOTE, 'pacote de dados diferente do esperado'
    with ZipFile(BytesIO(bruto)) as z:
        n = [x for x in z.namelist() if x.endswith('pacote_e27_90_10.zip')]
        interno = z.read(n[0]) if n else None
    P = ZipFile(BytesIO(interno if interno else bruto))
    pre = 'matrizes_e27/'
    with np.load(BytesIO(P.read(pre + 'semanas_matrizes.npz')), allow_pickle=False) as w, \
            np.load(BytesIO(P.read(pre + 'matriz_9010.npz')), allow_pickle=False) as o:
        nomes = [str(v) for v in o['feature_names'][:90]]
        mt, x, pico = w['mt'], w['X'], w['max_x']
        stop = int(np.searchsorted(mt, 1793877694 - 7200, side='right'))
        cab = list(csv.DictReader(P.read(pre + 'semanas_datas.csv').decode().splitlines()))
        linhas = list(csv.DictReader(P.read(pre + 'semanas_tokens.csv').decode().splitlines()))
        dados = {}

        def lim(m):
            m = np.array(m[:, :90], dtype=np.float32, order='C', copy=True)
            m[~np.isfinite(m)] = np.nan
            return m
        for j in (1, 2, 3, 4):
            if j == 4:
                dados[4] = (lim(o['X']), (o['max_x'] >= 3).astype(int), lim(o['V']), (o['test_max_x'] >= 3).astype(int))
                continue
            n = int([r for r in cab if int(r['window']) == j][0]['train_count'])
            rr = [r for r in linhas if int(r['window']) == j]
            ok = np.array([float(r['mt']) <= mt[stop - 1] for r in rr])
            yv = np.array([float(r['max_x']) >= 3 for r in rr])[ok].astype(int)
            dados[j] = (lim(x[:n]), (pico[:n] >= 3).astype(int), lim(w[f'V{j}'][ok]), yv)
    assert (len(dados[4][0]), len(dados[4][2])) == (43072, 4788)
    return nomes, dados


def montar_fila(nomes):
    fila = [('p%02d' % i, 'ruido', str(i), 'placebo', 'ruido_%02d' % i) for i in range(N_PLACEBO)]
    R = []
    for a, b in combinations(nomes, 2):
        for op in OPS:
            ident = 'arith_' + hashlib.blake2s(f'{a}|{b}|{op}'.encode(), digest_size=6).hexdigest()
            R.append((ident, a, b, op, f'{a} {OPS[op]} {b}'))
    assert len(R) == 12015 == len({r[0] for r in R})
    np.random.default_rng(42).shuffle(R)
    return fila + [tuple(r) for r in R]


def coluna(dados, pos, rec, j):
    ident, a, b, op, _ = rec
    if op == 'placebo':
        r = np.random.default_rng([int(b), j])
        return (r.normal(size=len(dados[j][0])).astype(np.float32), r.normal(size=len(dados[j][2])).astype(np.float32))
    s = []
    for m in (dados[j][0], dados[j][2]):
        p, q = m[:, pos[a]].astype(np.float64), m[:, pos[b]].astype(np.float64)
        with np.errstate(all='ignore'):
            v = p * q if op == 'mul' else p - q if op == 'sub' else np.where(q != 0, p / np.where(q != 0, q, 1), np.nan)
        v = np.where(np.isfinite(v), v, np.nan).astype(np.float32)
        v[~np.isfinite(v)] = np.nan       # float32 pode estourar na conversão
        s.append(v)
    return s[0], s[1]


def ajustar(dados, j, seeds, extra=None):
    X, y, V, yv = dados[j]
    if extra is not None:
        X, V = np.column_stack((X, extra[0])), np.column_stack((V, extra[1]))
    p = np.mean([lgb.LGBMClassifier(**PARAMS, random_state=s).fit(X, y).predict_proba(V)[:, 1] for s in seeds], axis=0)
    return float(average_precision_score(yv, p)), float(roc_auc_score(yv, p))


class Banco:
    def __init__(self, saida, copia):
        self.saida, self.copia = Path(saida), Path(copia) if copia else None
        self.saida.mkdir(parents=True, exist_ok=True)
        if self.copia:
            self.copia.mkdir(parents=True, exist_ok=True)
        self.arq = self.saida / 'checkpoint_binario_3x.sqlite3'
        rem = self.copia / self.arq.name if self.copia else None
        if rem and rem.is_file() and not self.arq.is_file():
            shutil.copyfile(rem, self.arq)
            print('checkpoint recuperado da cópia', flush=True)
        self.db = sqlite3.connect(self.arq)
        self.db.executescript("""
          PRAGMA synchronous=FULL;
          CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
          CREATE TABLE IF NOT EXISTS res(id TEXT, col1 TEXT, col2 TEXT, op TEXT, formula TEXT, fase INT, janela INT,
            seeds INT, ap REAL, auc REAL, d_ap REAL, d_auc REAL, seg REAL, salvo_em TEXT, PRIMARY KEY(id, fase, janela));
        """)
        c = self.db.execute("SELECT value FROM meta WHERE key='config'").fetchone()
        if c and json.loads(c[0]) != CFG:
            raise SystemExit('O checkpoint pertence a outra configuracao.')
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES('config',?)", (json.dumps(CFG),))
            self.db.execute("INSERT OR IGNORE INTO meta VALUES('lightgbm',?)", (lgb.__version__,))

    def feito(self, fase, j):
        return {r[0] for r in self.db.execute('SELECT id FROM res WHERE fase=? AND janela=?', (fase, j))}

    def gravar(self, rec, fase, j, seeds, ap, auc, base, seg):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO res VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                            (*rec[:5], fase, j, seeds, ap, auc, ap - base[0], auc - base[1], seg, time.strftime('%Y-%m-%dT%H:%M:%S')))

    def importar(self, arq):
        with sqlite3.connect(Path(arq).resolve().as_uri() + '?mode=ro', uri=True) as d:
            if json.loads(d.execute("SELECT value FROM meta WHERE key='config'").fetchone()[0]) != CFG:
                raise SystemExit(f'{arq}: outra configuracao')
            ls = d.execute('SELECT * FROM res').fetchall()
        with self.db:
            self.db.executemany('INSERT OR IGNORE INTO res VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)', ls)
        print(f'importado {arq}: {len(ls)} linhas', flush=True)

    def publicar(self):
        if not self.copia:
            return
        tmp = self.saida / 'snap.sqlite3'
        tmp.unlink(missing_ok=True)
        with sqlite3.connect(tmp) as d:
            self.db.backup(d)
        shutil.copyfile(tmp, self.copia / (self.arq.name + '.tmp'))
        os.replace(self.copia / (self.arq.name + '.tmp'), self.copia / self.arq.name)
        self.resumo(self.copia)

    def resumo(self, pasta):
        for fase in (1, 2, 3):
            r = self.ranking(fase)
            with (pasta / f'ranking_fase{fase}.csv').open('w', encoding='utf-8-sig', newline='') as f:
                w = csv.writer(f, delimiter=';')
                w.writerow(['formula', 'op', 'janelas', 'd_ap_medio', 'z_vs_placebo', 'positivas', 'd_ap_por_janela'])
                w.writerows(r)

    def ranking(self, fase):
        nj = {1: 2, 2: 4, 3: 4}[fase]
        q = ("SELECT id,formula,op,janela,d_ap FROM res WHERE " + ('fase IN (1,2)' if fase == 2 else 'fase=%d' % fase))
        d = {}
        for i, f, o, j, v in self.db.execute(q):
            d.setdefault(i, (f, o, {}))[2][j] = v
        d = {i: v for i, v in d.items() if len(v[2]) == nj}
        pl = np.array([np.mean(list(v[2].values())) for v in d.values() if v[1] == 'placebo'])
        m, s = (pl.mean(), pl.std(ddof=1)) if len(pl) >= 5 else (0., 1e9)
        out = [[f, o, len(v), round(float(np.mean(list(v.values()))), 5), round(float((np.mean(list(v.values())) - m) / s), 2),
                sum(x > 0 for x in v.values()), json.dumps({k: round(x, 5) for k, x in sorted(v.items())})]
               for f, o, v in d.values()]
        return sorted(out, key=lambda r: -r[3])


def principal():
    ap = argparse.ArgumentParser()
    ap.add_argument('dados')
    ap.add_argument('saida')
    ap.add_argument('copia', nargs='?', help='pasta para a cópia do checkpoint')
    ap.add_argument('--parte', default='1/1', help='i/n: faz só essa fatia das receitas (placebos em todas)')
    ap.add_argument('--max-horas', type=float, default=0)
    ap.add_argument('--ate-fase', type=int, default=3)
    ap.add_argument('--importar', nargs='*', default=[], help='checkpoints de outras partes')
    a = ap.parse_args()
    nomes, dados = carregar(a.dados)
    fila = montar_fila(nomes)
    pos = {n: i for i, n in enumerate(nomes)}
    B = Banco(a.saida, a.copia)
    for arq in a.importar:
        B.importar(arq)
    pi, pn = (int(v) for v in a.parte.split('/'))

    def fatia(recs):
        reais = [r for r in recs if r[3] != 'placebo']
        return [r for r in recs if r[3] == 'placebo'] + reais[pi - 1::pn]
    print(f'LightGBM {lgb.__version__} | {os.cpu_count()} threads | {len(fila)} receitas (12015 + {N_PLACEBO} placebos) '
          f'| bate 3x no treino J4: {dados[4][1].mean():.3f} | teste J4: {dados[4][3].mean():.3f}', flush=True)
    base1 = {j: ajustar(dados, j, [0]) for j in (1, 2, 3, 4)}
    print('baseline (seed 0): ' + ' | '.join(f'J{j} AP {v[0]:.4f} AUC {v[1]:.4f}' for j, v in base1.items()), flush=True)
    ult, novas, t0 = time.time(), 0, time.time()

    def lote(fase, recs, janelas, seeds, base):
        nonlocal ult, novas
        feitas = {j: B.feito(fase, j) for j in janelas}
        pend = [r for r in recs if any(r[0] not in feitas[j] for j in janelas)]
        for k, rec in enumerate(pend, 1):
            t = time.time()
            for j in janelas:
                if rec[0] in feitas[j]:
                    continue
                ex = coluna(dados, pos, rec, j)
                t1 = time.time()
                v = ajustar(dados, j, seeds, ex)
                B.gravar(rec, fase, j, len(seeds), v[0], v[1], base[j], time.time() - t1)
                feitas[j].add(rec[0])
            novas += 1
            if k <= 5 or k % 25 == 0:
                ds = ' '.join(f"J{j} {B.db.execute('SELECT d_ap FROM res WHERE id=? AND fase=? AND janela=?', (rec[0], fase, j)).fetchone()[0]:+.4f}" for j in janelas)
                print(f'fase {fase} {k}/{len(pend)} | {rec[4]:34s} {ds} | {time.time() - t:.1f}s '
                      f'| media {(time.time() - t0) / novas:.1f}s/receita', flush=True)
            if time.time() - ult > 300:
                B.publicar()
                ult = time.time()
                print(time.strftime('%H:%M:%S'), 'cópia salva', flush=True)
            if a.max_horas and time.time() - t0 > a.max_horas * 3600:
                print('limite de tempo atingido', flush=True)
                return False
        return True

    try:
        if not lote(1, fatia(fila), (2, 4), [0], base1) or a.ate_fase < 2:
            return
        topo = {r[0]: r[4] for r in B.ranking(1) if r[1] != 'placebo' and r[4] >= Z_MIN}
        sel2 = [r for r in fila if r[3] == 'placebo'] + sorted((r for r in fila if r[4] in topo), key=lambda r: -topo[r[4]])
        print(f'fase 1 completa: {len(topo)} receitas com z >= {Z_MIN} vao para a fase 2', flush=True)
        B.publicar()
        if not lote(2, fatia(sel2), (1, 3), [0], base1) or a.ate_fase < 3:
            return
        topo3 = {r[0]: r[4] for r in B.ranking(2) if r[1] != 'placebo' and r[4] >= Z_MIN}
        sel3 = ([r for r in fila if r[3] == 'placebo'][:PLACEBOS_F3]
                + sorted((r for r in fila if r[4] in topo3), key=lambda r: -topo3[r[4]]))
        print(f'fase 2 completa: {len(topo3)} receitas com z >= {Z_MIN} na media das 4 janelas vao para a fase 3', flush=True)
        B.publicar()
        base3 = {j: ajustar(dados, j, list(range(8))) for j in (1, 2, 3, 4)}
        if not lote(3, fatia(sel3), (1, 2, 3, 4), list(range(8)), base3):
            return
        print('FILA COMPLETA', flush=True)
    finally:
        B.publicar()
        if B.copia is None:
            B.resumo(B.saida)
        print('checkpoint gravado', flush=True)


if __name__ == '__main__':
    principal()
