"""Read-only benchmark diagnostics and a notebook for measured development results."""
import json
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
from nbclient import NotebookClient

from ml.challenger import SIGNATURE, metrics, purge
from ml.features import chronological_split
from ml.preprocessing import CLEANED


def audit():
    clean = pd.read_csv(CLEANED,parse_dates=["listing_date"])
    train,test,_,_ = chronological_split(clean)
    benchmark = pd.read_csv("artifacts/holdout.csv")
    np.testing.assert_allclose(test.price,benchmark.actual)
    pairs = ["brand","model"]
    seen = pd.MultiIndex.from_frame(test[pairs]).isin(pd.MultiIndex.from_frame(train[pairs]))
    values = benchmark.assign(seen_pair=seen)
    values["price_quartile"] = pd.qcut(values.actual,4,duplicates="drop").astype(str)
    grouped = {field:{str(key):{"n":len(group),**metrics(group.actual,group.predicted)}
                      for key,group in values.groupby(field) if len(group)>=2}
               for field in ("seen_pair","price_quartile","brand")}
    return dict(benchmark=metrics(values.actual,values.predicted),groups=grouped,
                legacy_holdout_rows=len(test),price_independent_overlap=len(test)-len(purge(train,test)),
                training_mileage_grid_share=float(train.mileage.mod(11000).eq(0).mean()),
                repeated_spec_town_share=float(train.duplicated(SIGNATURE,keep=False).mean()))


def main():
    output = Path("artifacts/challenger")
    report = json.loads((output/"evaluation.json").read_text(encoding="utf-8"))
    diagnostics = audit()
    (output/"benchmark_audit.json").write_text(json.dumps(diagnostics,indent=2,allow_nan=False),encoding="utf-8")
    cells = [
        nbf.v4.new_markdown_cell("# Challenging the production model\n\nThe published holdout is a historical benchmark. Development comparison uses nested forward folds from the original training period."),
        nbf.v4.new_code_cell("""from pathlib import Path
import json
import pandas as pd
p = Path('artifacts/challenger')
r = json.loads((p / 'evaluation.json').read_text(encoding='utf-8'))
audit = json.loads((p / 'benchmark_audit.json').read_text(encoding='utf-8'))
display(pd.DataFrame(r['models']).T.round(3))
print('Selected for independent testing:', r['selected'])
display(pd.Series(audit['benchmark']).round(3))"""),
        nbf.v4.new_markdown_cell("## Error analysis and interval calibration\n\nThe price-independent listing signature is conservative because mileage is binned. The 80% CQR adjustment is estimated on a separate date block in each fold."),
        nbf.v4.new_code_cell("""display(pd.DataFrame(audit['groups']['seen_pair']).T[['n','mae','mape_percent']])
display(pd.DataFrame(audit['groups']['price_quartile']).T[['n','mae']])
display(pd.DataFrame([{'fold': f['fold'], 'n': f['validation'],
    **{f'{name}_{k}': v for name in ['interval_raw','interval_conformal'] for k,v in f[name].items()}}
    for f in r['folds']]))"""),
        nbf.v4.new_markdown_cell("## SHAP and promotion\n\nExact interventional Shapley values decompose the candidate prediction on the original price scale. Evaluation on a fresh sample is required before promotion."),
        nbf.v4.new_code_cell("""display(pd.Series(r['global_shap']).sort_values(ascending=False))
print('Maximum additivity error:', r['shap_max_additivity_error'])
print('Independent test:', r['fresh_test'])"""),
    ]
    notebook = nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
    NotebookClient(notebook,timeout=120,resources={"metadata":{"path":str(Path.cwd())}}).execute()
    nbf.write(notebook, "notebooks/10_challenger_validation.ipynb")
    print(json.dumps(diagnostics["benchmark"],indent=2))
    print("Price-independent overlap:",diagnostics["price_independent_overlap"])
    print("Intervals:", {name:{metric:float(np.average([f[name][metric] for f in report["folds"]],
            weights=[f["validation"] for f in report["folds"]])) for metric in ("coverage","width")}
            for name in ("interval_raw","interval_conformal")})


if __name__ == "__main__":
    main()
