import json
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

def run():
    sections = [
        ("Tolerance-focused model comparison", """import json
from pathlib import Path
import pandas as pd
r = json.loads(Path('artifacts/tolerance/evaluation.json').read_text())
display(pd.DataFrame(r['models']).T.round(3))
print('Selected on grouped forward validation:', r['selected'])
print('Fresh independent test:', r['fresh_test'])"""),
        ("Error analysis", """display(pd.Series(r['audit']))
for field, rows in r['breakdown'].items():
    print(field)
    display(pd.DataFrame(rows).round(3))"""),
        ("Interval checks and SHAP", """for key in ('raw_interval', 'conformal_interval'):
    n = sum(f['validation'] for f in r['folds'])
    print(key, sum(f[key]['covered'] for f in r['folds']) / n,
          sum(f[key]['width'] * f['validation'] for f in r['folds']) / n)
display(pd.Series(r['global_shap']).sort_values(ascending=False))
print('Max additivity error:', max(e['error'] for e in r['shap']))"""),
    ]
    cells = [nbf.v4.new_markdown_cell(
        "# AutoValue LK tolerance experiment\n\nBoth previous test splits are excluded from development. "
        "The shared validation folds are ordered by date and purge previously seen listing groups. "
        "A fresh sample is required for a release decision.")]
    for title, code in sections:
        cells.extend([nbf.v4.new_markdown_cell("## " + title), nbf.v4.new_code_cell(code)])
    notebook = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec":{
        "name":"python3","display_name":"Python 3","language":"python"}})
    NotebookClient(notebook, timeout=120, resources={"metadata":{"path":str(Path.cwd())}}).execute()
    nbf.write(notebook,"notebooks/11_tolerance_optimization.ipynb")

if __name__=="__main__":
    run()
