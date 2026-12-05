"""Generate notebook walkthroughs from the shared pipeline and recorded artifacts."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

SETUP = """from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display
from ml.preprocessing import CLEANED
audit = json.loads(CLEANED.with_name('audit.json').read_text(encoding='utf-8'))
experiment = json.loads(Path('artifacts/experiment.json').read_text(encoding='utf-8'))
"""

SECTIONS = [
    ("data_understanding", "Inspect the supplied dataset",
     "A target must be measured, available, and relevant to the task.",
     "print(audit['original_records'], len(audit['original_columns']))\ndisplay(pd.DataFrame({'type': audit['raw_types'], 'missing': audit['raw_missing']}))",
     "The date window describes recorded listings. The price unit must be verified independently."),
    ("data_preprocessing", "Reproduce cleaning",
     "Clean numeric values and normalize independent categorical fields before splitting.",
     "from ml.preprocessing import clean\nframe, reproduced = clean('car_price_dataset.csv', audit['price_multiplier'])\nassert reproduced == audit\nprint({k:v for k,v in audit.items() if k.startswith('removed')})",
     "Exact duplicates are removed after dropping the export index. Valid high prices are retained."),
    ("exploratory_data_analysis", "Explore distributions and representation",
     "Inspect the price tail and mileage resolution before choosing features.",
     "for figure in ['price_distribution', 'brand_distribution', 'mileage_versus_price']:\n    display(Image(filename=f'results/figures/{figure}.png'))",
     "Mileage values repeat at regular intervals. Brand imbalance limits inferences on rare categories."),
    ("feature_engineering", "Compare feature variants",
     "Mileage per year uses a fixed 2025 reference to preserve inference parity.",
     "display(pd.DataFrame({k:v['feature_ablation'] for k,v in experiment['models'].items()}).T)",
     "Each model uses the feature variant with the lower default forward-validation MAE."),
    ("model_training", "Separate development and holdout",
     "Validation blocks occur after their training blocks. Probable relistings are purged from evaluation.",
     "print(experiment['cutoff'], experiment['training_rows'], experiment['test_rows'], experiment['purged_test_rows'])\ndisplay(pd.DataFrame(experiment['fold_sizes'], columns=['fit', 'validation']))",
     "The shared ml.train pipeline fits folds independently and locks selection before test scoring."),
    ("hyperparameter_tuning", "Read the recorded Optuna trials",
     "Tree depth controls interaction capacity. Regularization and subsampling constrain variance.",
     "for name, model in experiment['models'].items():\n    if model['trials']:\n        print(name, model['params'])\n        display(pd.DataFrame(model['trials'])[['number', 'state', 'value', 'seconds']])",
     "Fallback to default parameters is allowed when their forward-validation MAE is lower."),
    ("model_evaluation", "Evaluate independent later listings",
     "MAE is the primary metric. RMSE exposes larger errors and MAPE is computed on strictly positive labels.",
     "print('Selected:', experiment['selected'])\ndisplay(pd.read_csv('results/model_comparison.csv'))\ndisplay(Image(filename='results/figures/actual_vs_predicted.png'))",
     "The holdout reflects a narrow later part of the same historical dataset."),
    ("quantile_regression", "Check interval coverage",
     "Fit separate 0.10 and 0.90 quantiles and order them when crossing occurs.",
     "display(pd.Series(experiment['intervals']))\ndisplay(pd.DataFrame(experiment['error_groups']['price_bin']))",
     "An 80% nominal interval describes an intended frequency across listings. Coverage is empirical."),
    ("shap_explainability", "Explain actual predictions",
     "SHAP decomposes a fitted prediction around its baseline.",
     "from ml.predict import Predictor\nfrom ml.preprocessing import FEATURES\npredictor = Predictor('artifacts')\nvehicle = predictor.support.iloc[0][FEATURES].to_dict()\nresult = predictor.predict(vehicle)\nprint(result['explanation']['additive'])\ndisplay(pd.DataFrame(result['explanation']['contributions']))\ndisplay(Image(filename='results/figures/shap_beeswarm.png'))",
     "Model contributions are associations. Cash units require a verified source conversion."),
]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    folder = Path("notebooks")
    folder.mkdir(exist_ok=True)
    for number, (name, heading, concept, code, conclusion) in enumerate(SECTIONS, 1):
        notebook = nbf.v4.new_notebook(cells=[
            nbf.v4.new_markdown_cell(f"# {heading}\n\n{concept}\n\nRun the README pipeline first."),
            nbf.v4.new_code_cell(SETUP + "\n" + code),
            nbf.v4.new_markdown_cell(f"## Conclusion\n\n{conclusion}"),
        ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        if args.execute:
            NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
        nbf.write(notebook, folder / f"{number:02d}_{name}.ipynb")


if __name__ == "__main__":
    main()
