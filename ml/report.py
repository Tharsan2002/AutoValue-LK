import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.features import feature_frame
from ml.preprocessing import CLEANED


def save_plot(directory, name, draw):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    draw(ax)
    ax.set_title(name.replace("_", " ").capitalize())
    fig.savefig(directory / f"{name}.png", dpi=170)
    plt.close(fig)


def eda():
    directory = Path("results/figures")
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(CLEANED)
    unit = json.loads(CLEANED.with_name("audit.json").read_text(encoding="utf-8"))["unit"]
    save_plot(directory, "price_distribution", lambda ax: (ax.hist(frame.price, bins=45), ax.set_xlabel(unit)))
    save_plot(directory, "upper_price_tail", lambda ax: (ax.hist(frame.loc[frame.price.ge(frame.price.quantile(.95)), "price"], bins=25), ax.set_xlabel(unit)))
    for by in ["brand", "model"]:
        counts = frame.groupby(["brand", "model"] if by == "model" else "brand").size().nlargest(12)
        counts.index = [" / ".join(item) for item in counts.index] if by == "model" else counts.index
        save_plot(directory, f"{by}_distribution", lambda ax: counts.sort_values().plot.barh(ax=ax))
    for col in ["manufacturing_year", "mileage", "engine_capacity"]:
        save_plot(directory, f"{col}_versus_price", lambda ax: (
            ax.scatter(frame[col], frame.price, s=5, alpha=.17), ax.set(xlabel=col, ylabel=unit)))
    for col in ["brand", "model", "fuel_type", "transmission", "condition"]:
        groups = ["brand", "model"] if col == "model" else [col]
        subset = frame.groupby(groups).size().nlargest(10)
        labels = [" / ".join(x) if isinstance(x, tuple) else x for x in subset.index]
        grouped = frame.groupby(groups)
        save_plot(directory, f"price_by_{col}", lambda ax: (
            ax.boxplot([grouped.get_group(k if isinstance(k, tuple) else (k,)).price for k in subset.index],
                       tick_labels=labels, vert=False), ax.set_xlabel(unit)))
    corr = frame.select_dtypes("number").corr()
    save_plot(directory, "numeric_correlations", lambda ax: (
        ax.figure.colorbar(ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm"), ax=ax),
        ax.set_xticks(range(len(corr)), corr.columns, rotation=25), ax.set_yticks(range(len(corr)), corr.columns)))
    audit = json.loads(CLEANED.with_name("audit.json").read_text(encoding="utf-8"))
    missing = pd.Series(audit["raw_missing"])
    save_plot(directory, "raw_missing_values", lambda ax: (missing.plot.barh(ax=ax), ax.set_xlim(0, 1)))
    print(f"EDA figures written to {directory}")


def evaluation():
    import catboost
    import joblib
    import shap
    from ml.explain import shap_values

    directory = Path("results/figures")
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = Path("artifacts")
    exp = json.loads((artifacts / "experiment.json").read_text(encoding="utf-8"))
    holdout = pd.read_csv(artifacts / "holdout.csv")
    model = (catboost.CatBoostRegressor().load_model(str(artifacts / "point.cbm"))
             if exp["selected"] == "catboost" else joblib.load(artifacts / "point.joblib"))
    support = pd.read_csv(artifacts / "support.csv")
    frame = feature_frame(support.sample(min(300, len(support)), random_state=42), exp["engineered"])
    values, baseline = shap_values(model, exp["selected"], frame)
    preds = model.predict(frame)
    np.testing.assert_allclose(baseline + values.sum(axis=1), preds, rtol=1e-4, atol=1e-4)
    rank = pd.Series(np.abs(values).mean(axis=0), index=frame.columns).sort_values(ascending=False)
    result = dict(sample_size=len(frame), sample="seeded sample of training listings", output_scale=exp["dataset"]["unit"],
                  methodology="Exact native TreeSHAP, TreeExplainer, or linear SHAP by selected estimator",
                  mean_absolute_shap=[dict(feature=k, mean_absolute_shap=v) for k,v in rank.items()],
                  maximum_additivity_error=float(np.abs(preds-baseline-values.sum(axis=1)).max()))
    (artifacts / "global_shap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    data = frame.copy()
    for col in data.select_dtypes(exclude="number"):
        data[col] = np.nan
    shap.plots.beeswarm(shap.Explanation(values=values, base_values=baseline, data=data.to_numpy(),
                                         feature_names=list(frame.columns)), show=False)
    plt.savefig(directory / "shap_beeswarm.png", dpi=170, bbox_inches="tight")
    plt.close()
    save_plot(directory, "global_shap", lambda ax: rank.sort_values().plot.barh(ax=ax))
    best_numeric = rank.loc[rank.index.isin(frame.select_dtypes("number").columns)].index[:2]
    for name in best_numeric:
        save_plot(directory, f"shap_dependence_{name}", lambda ax: (
            ax.scatter(frame[name], values[:, frame.columns.get_loc(name)], s=8, alpha=.4),
            ax.set(xlabel=name, ylabel="SHAP contribution")))
    residual = holdout.actual - holdout.predicted
    save_plot(directory, "actual_vs_predicted", lambda ax: (
        ax.scatter(holdout.actual, holdout.predicted, s=7, alpha=.3),
        ax.plot([holdout.actual.min(), holdout.actual.max()], [holdout.actual.min(), holdout.actual.max()]),
        ax.set(xlabel="Actual", ylabel="Predicted")))
    save_plot(directory, "residual_distribution", lambda ax: ax.hist(residual, bins=40))
    save_plot(directory, "residuals_vs_predictions", lambda ax: ax.scatter(holdout.predicted, residual, s=7, alpha=.3))
    for group in ["brand", "price_bin", "manufacturing_year"]:
        groups = pd.DataFrame(exp["error_groups"][group]).nlargest(12, "n").set_index(group)
        save_plot(directory, f"error_by_{group}", lambda ax: groups.mae.sort_values().plot.barh(ax=ax))
    table = pd.DataFrame([dict(model=name, validation_mae=m["selection_mae"], default_validation_mae=m["default_validation_mae"],
                               tuned_validation_mae=m["tuned_validation_mae"], training_seconds=m["fit_seconds"], **m["test"])
                          for name,m in exp["models"].items()])
    table.to_csv(directory.parent / "model_comparison.csv", index=False)
    save_plot(directory, "model_performance", lambda ax: table.set_index("model")[["validation_mae", "mae"]].plot.barh(ax=ax))
    for name, info in exp["models"].items():
        trials = [t for t in info["trials"] if t["state"] == "COMPLETE"]
        if trials:
            save_plot(directory, f"{name}_optuna_history", lambda ax: ax.plot(
                [t["number"] for t in trials], [t["value"] for t in trials], marker="o"))
        if info.get("parameter_importance"):
            save_plot(directory, f"{name}_optuna_importance", lambda ax: pd.Series(info["parameter_importance"]).sort_values().plot.barh(ax=ax))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import sys
    if "--eda" in sys.argv:
        eda()
    else:
        evaluation()
