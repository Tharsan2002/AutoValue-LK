"""Write an academic model card from the evaluated production artifacts."""
import json
from pathlib import Path


def main():
    artifacts = Path("artifacts")
    experiment = json.loads((artifacts / "experiment.json").read_text(encoding="utf-8"))
    shap = json.loads((artifacts / "global_shap.json").read_text(encoding="utf-8"))
    selected = experiment["selected"]
    model = experiment["models"][selected]
    intervals = experiment["intervals"]
    lines = [
        "# AutoValue LK model card", "",
        f"Selected estimator: **{selected}**. Its forward-validation MAE was {model['selection_mae']:.3f}, the lowest among the evaluated configurations.", "",
        f"Target scale: `{experiment['dataset']['unit']}`. Train/test boundary: {experiment['cutoff']}. "
        f"Training records: {experiment['training_rows']:,}. Holdout records: {experiment['test_rows']:,}. "
        f"Purged likely relistings: {experiment['purged_test_rows']:,}.", "",
        "| Model | Default CV MAE | Tuned CV MAE | Test MAE | Test RMSE | Test R² | Test MAPE | Fit s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, entry in experiment["models"].items():
        test = entry["test"]
        tuned = f"{entry['tuned_validation_mae']:.3f}" if entry["tuned_validation_mae"] is not None else "—"
        lines.append(f"| {name} | {entry['default_validation_mae']:.3f} | {tuned} | "
                     f"{test['mae']:.3f} | {test['rmse']:.3f} | {test['r2']:.3f} | "
                     f"{test['mape_percent']:.2f}% | {entry['fit_seconds']:.2f} |")
    lines += [
        "", "## Selected settings", "", "```json", json.dumps(model["fit_params"], indent=2), "```", "",
        f"Training MAE was {model['train_mae']:.3f} and validation MAE was {model['selection_mae']:.3f}. "
        "The difference includes both fitting optimism and changes in listing composition over time.", "",
        "## Prediction intervals", "",
        f"CatBoost 0.10 and 0.90 quantile models covered {intervals['empirical_coverage']:.2%} of later listings. "
        f"Average interval width was {intervals['width']:.3f}. "
        f"There were {intervals['crossings']} quantile crossings before ordering. "
        f"Lower and upper pinball losses were {intervals['lower_loss']:.3f} and {intervals['upper_loss']:.3f}.",
        "",
        f"Range classification is {'enabled' if intervals['empirical_coverage'] >= .75 else 'disabled'} under the 75% minimum-coverage rule. "
        "The interval is an estimate for historical listing prices.", "",
        "## SHAP", "",
        f"Global importance uses {shap['sample_size']} sampled development records. "
        f"Maximum observed additivity error was {shap['maximum_additivity_error']:.6g}. "
        "The most influential inputs by mean absolute attribution were "
        + ", ".join(item["feature"] for item in shap["mean_absolute_shap"][:3]) + ".", "",
        "## Limitations", "",
        "The data cover a short historical window. Mileage is discretized, model categories are sparse, "
        "and asking prices can differ from negotiated sale prices. The experiment "
        "cannot establish causal effects or forecast future prices. See the [data card](../data/DATA_CARD.md).",
        "",
    ]
    Path("docs/model_card.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
