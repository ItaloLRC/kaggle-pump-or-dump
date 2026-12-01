"""Junta scripts com células `# %%` em um notebook. Uso: build_nb.py SAIDA.ipynb PARTE.py [PARTE.py ...]"""
import re
import sys
from pathlib import Path

import nbformat
from nbformat import v4

out, *parts = sys.argv[1:]
cells = []
for part in parts:
    for chunk in re.split(r'^# %%', Path(part).read_text(encoding='utf-8'), flags=re.M)[1:]:
        kind, body = chunk.split('\n', 1)
        if kind.strip() == '[markdown]':
            text = '\n'.join(re.sub(r'^# ?', '', line) for line in body.strip().splitlines())
            cells.append(v4.new_markdown_cell(text))
        else:
            cells.append(v4.new_code_cell(body.strip()))
for i, cell in enumerate(cells):
    cell['id'] = f'celula-{i}'
kernel = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nb = v4.new_notebook(cells=cells, metadata={'kernelspec': kernel, 'language_info': {'name': 'python'}})
Path(out).write_text(nbformat.writes(nb) + '\n', encoding='utf-8', newline='\n')
