"""Junta src/features.py, as features novas e a avaliação em um único script para o Kaggle (fe_manual.py)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE.parent / 'src/features.py').read_text(encoding='utf-8')
new = (HERE / 'corpo_fe.py').read_text(encoding='utf-8')
CURVE = "columns=CURVE_COLS, filters=[('failed', '==', 0)])"
FILTER = '    a = a[a.mint.isin(universe)].reset_index(drop=True)\n'
for old, repl in [
    ("pd.DataFrame({'mint': test.mint, 'tp': 0.0}).to_csv('submission.csv', index=False)\n", ''),
    (CURVE, 'columns=CURVE_COLS + CURVE_EXTRA)'),
    ('columns=AMM_COLS)', 'columns=list(dict.fromkeys(AMM_COLS + AMM_EXTRA)))'),
    (FILTER, FILTER + '    NEW_L.append(fe_features(c, a))\n    c = c[c.failed == 0].reset_index(drop=True)\n'),
    ('tapes, E_POOL, E_CURVE = [], [], []', 'tapes, E_POOL, E_CURVE, NEW_L = [], [], [], []'),
    ('creator = (pd.read_csv', new + '\n\ncreator = (pd.read_csv'),
    ('del tapes; gc.collect()',
     "del tapes; gc.collect()\nNEW = pd.concat(NEW_L).rename_axis('mint').reset_index().drop_duplicates('mint')"),
]:
    assert src.count(old) == 1, old
    src = src.replace(old, repl)
(HERE / 'fe_manual.py').write_text(src + '\n' + (HERE / 'avaliacao.py').read_text(encoding='utf-8'), encoding='utf-8')
