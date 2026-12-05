import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import catboost
import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, mean_pinball_loss, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from ml.features import chronological_split, feature_frame, purge_overlap
from ml.preprocessing import CAT, CLEANED, FEATURES, NUM

SEED = 42
NAMES = ("linear", "random_forest", "xgboost", "catboost")
ARTIFACTS = Path("artifacts")


def model(name, columns, params):
    if name == "catboost":
        return catboost.CatBoostRegressor(cat_features=CAT, random_seed=SEED, thread_count=2,
                                         verbose=False, allow_writing_files=False, **params)
    estimators = {
        "linear": lambda: LinearRegression(tol=1e-9),
        "random_forest": lambda: RandomForestRegressor(random_state=SEED, n_jobs=2, **params),
        "xgboost": lambda: XGBRegressor(random_state=SEED, n_jobs=2, tree_method="hist", **params),
    }
    encoder = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=3), CAT)],
                                remainder="passthrough")
    return make_pipeline(encoder, estimators[name]())


def parameters(trial, name):
    if name == "random_forest":
        return dict(n_estimators=trial.suggest_int("n_estimators", 80, 240, step=40),
                    max_depth=trial.suggest_int("max_depth", 8, 28),
                    min_samples_split=trial.suggest_int("min_samples_split", 2, 12),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
                    max_features=trial.suggest_float("max_features", .35, 1))
    if name == "xgboost":
        return dict(n_estimators=trial.suggest_int("n_estimators", 120, 480, step=60),
                    max_depth=trial.suggest_int("max_depth", 3, 8),
                    learning_rate=trial.suggest_float("learning_rate", .025, .2, log=True),
                    subsample=trial.suggest_float("subsample", .65, 1),
                    colsample_bytree=trial.suggest_float("colsample_bytree", .55, 1),
                    reg_alpha=trial.suggest_float("reg_alpha", .0001, 3, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", .2, 15, log=True))
    return dict(iterations=trial.suggest_int("iterations", 250, 750, step=100),
                depth=trial.suggest_int("depth", 4, 8),
                learning_rate=trial.suggest_float("learning_rate", .025, .2, log=True),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
                random_strength=trial.suggest_float("random_strength", .02, 2, log=True),
                bagging_temperature=trial.suggest_float("bagging_temperature", 0, 2),
                bootstrap_type="Bayesian")


def validation_folds(train):
    dates = np.sort(train.listing_date.unique())
    for earlier, later in TimeSeriesSplit(n_splits=5).split(dates):
        fit = train.loc[train.listing_date.isin(dates[earlier])]
        check = purge_overlap(fit, train.loc[train.listing_date.isin(dates[later])])
        yield fit, check


def score(name, params, engineered, folds, trial=None):
    errors = []
    for step, (fit, check) in enumerate(folds):
        x = feature_frame(fit, engineered)
        estimator = model(name, x.columns, params).fit(x, fit.price)
        errors.append(mean_absolute_error(check.price, estimator.predict(feature_frame(check, engineered))))
        if trial is not None:
            trial.report(float(np.mean(errors)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(errors))


def regression_metrics(actual, predicted):
    return dict(mae=mean_absolute_error(actual, predicted), rmse=mean_squared_error(actual, predicted) ** .5,
                r2=r2_score(actual, predicted), mape_percent=100 * mean_absolute_percentage_error(actual, predicted))


def run(trials, output):
    data = pd.read_csv(CLEANED, parse_dates=["listing_date"])
    audit = json.loads(CLEANED.with_name("audit.json").read_text(encoding="utf-8"))
    train, test, cutoff, purged = chronological_split(data)
    folds = list(validation_folds(train))
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in NAMES:
        started = time.perf_counter()
        variants = {str(flag): score(name, {}, flag, folds) for flag in (False, True)}
        engineered = min(variants, key=variants.get) == "True"
        entry = dict(default_validation_mae=min(variants.values()), feature_ablation=variants,
                     engineered=engineered, params={}, tuned_validation_mae=None, trials=[])
        if name != "linear":
            study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED),
                                        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2))
            study.optimize(lambda trial: score(name, parameters(trial, name), engineered, folds, trial),
                           n_trials=trials)
            best = study.best_trial
            entry.update(params=parameters(best, name), tuned_validation_mae=best.value,
                         trials=[dict(number=t.number, value=t.value, state=t.state.name,
                                      parameters=t.params, distributions={k: str(v) for k, v in t.distributions.items()},
                                      seconds=t.duration.total_seconds())
                                 for t in study.trials])
            if len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE])) >= 2:
                try:
                    entry["parameter_importance"] = optuna.importance.get_param_importances(study)
                except ValueError:
                    entry["parameter_importance"] = {}
        tuned = entry["tuned_validation_mae"]
        entry["selection_mae"] = min(entry["default_validation_mae"], tuned) if tuned is not None else entry["default_validation_mae"]
        entry["fit_params"] = entry["params"] if tuned == entry["selection_mae"] else {}
        entry["search_seconds"] = time.perf_counter() - started
        results[name] = entry
    selected = min(results, key=lambda name: results[name]["selection_mae"])
    estimators = {}
    predictions = {}
    for name, entry in results.items():
        x = feature_frame(train, entry["engineered"])
        started = time.perf_counter()
        estimator = model(name, x.columns, entry["fit_params"]).fit(x, train.price)
        if name == "linear":
            encoded_train = estimator.steps[0][1].transform(x)
            estimator.steps[-1][1].training_mean_ = np.asarray(encoded_train.mean(axis=0)).ravel()
        entry["fit_seconds"] = time.perf_counter() - started
        predicted = estimator.predict(feature_frame(test, entry["engineered"]))
        entry["test"] = regression_metrics(test.price, predicted)
        entry["train_mae"] = mean_absolute_error(train.price, estimator.predict(x))
        estimators[name] = estimator
        predictions[name] = predicted
    configured = results[selected]["engineered"]
    x, xt = feature_frame(train, configured), feature_frame(test, configured)
    bounds = []
    for quantile in (.1, .9):
        estimator = model("catboost", x.columns, dict(iterations=500, depth=6, learning_rate=.06,
                                                     loss_function=f"Quantile:alpha={quantile}")).fit(x, train.price)
        filename = f"quantile_{quantile}.cbm"
        estimator.save_model(str(output / filename))
        reloaded = catboost.CatBoostRegressor().load_model(str(output / filename))
        np.testing.assert_allclose(estimator.predict(xt), reloaded.predict(xt))
        bounds.append(reloaded.predict(xt))
    lower, upper = np.minimum(*bounds), np.maximum(*bounds)
    covered = (test.price >= lower) & (test.price <= upper)
    errors = test.assign(actual=test.price, predicted=predictions[selected], covered=covered,
                         width=upper-lower)
    errors["absolute_error"] = (errors.actual-errors.predicted).abs()
    errors["price_bin"] = pd.qcut(errors.actual, 4, duplicates="drop").astype(str)
    groups = {field: errors.groupby(field).agg(n=("actual", "size"), mae=("absolute_error", "mean"),
                                              coverage=("covered", "mean"), width=("width", "mean"))
              .reset_index().to_dict("records") for field in ["brand", "price_bin", "manufacturing_year"]}
    saved = estimators[selected]
    if selected == "catboost":
        saved.save_model(str(output / "point.cbm"))
        recovered = catboost.CatBoostRegressor().load_model(str(output / "point.cbm"))
    else:
        joblib.dump(saved, output / "point.joblib", compress=3)
        recovered = joblib.load(output / "point.joblib")
    np.testing.assert_allclose(recovered.predict(xt), predictions[selected])
    metadata = dict(dataset=audit, selected=selected, engineered=configured, features=list(x.columns),
                    seed=SEED, cutoff=cutoff.date().isoformat(), training_rows=len(train),
                    test_rows=len(test), purged_test_rows=purged, fold_sizes=[[len(a), len(b)] for a,b in folds],
                    models=results, intervals=dict(nominal_coverage=.8, empirical_coverage=float(covered.mean()),
                    width=float((upper-lower).mean()), crossings=int((bounds[0]>bounds[1]).sum()),
                    lower_loss=mean_pinball_loss(test.price, bounds[0], alpha=.1),
                    upper_loss=mean_pinball_loss(test.price, bounds[1], alpha=.9)),
                    error_groups=groups, versions=dict(python=platform.python_version(),
                    **{p: version(p) for p in ["numpy", "pandas", "scikit-learn", "joblib", "catboost", "xgboost", "shap"]}))
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    train[FEATURES].to_csv(output / "support.csv", index=False)
    errors[["actual", "predicted", "covered", "width", "brand", "price_bin"]].to_csv(output / "holdout.csv", index=False)
    print(json.dumps({name: dict(cv=e["selection_mae"], test=e["test"]) for name,e in results.items()}, indent=2))
    print("Selected:", selected, "interval:", metadata["intervals"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    run(args.trials, args.output)
