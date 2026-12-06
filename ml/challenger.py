"""Isolated temporal challenger experiment. The legacy holdout is never scored."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from ml.features import feature_frame
from ml.preprocessing import CAT, CLEANED, FEATURES, NUM
from ml.train import regression_metrics
from ml.challenger_model import Challenger, exact_shap, conformal_adjustment

NAMES = ["catboost", "xgboost", "lightgbm"]

# Price-independent relisting screen. Exact specification and town matches
# can also describe distinct cars, especially with the binned mileage.
SIGNATURE = FEATURES + ["town"]
OUT = Path("artifacts/challenger")


def metrics(actual, predicted):
    actual = np.asarray(actual)
    error = np.abs(actual - predicted)
    return {**regression_metrics(actual, predicted), "median_absolute_error": float(np.median(error)),
            **{f"within_{n}_percent": float(np.mean(error / actual <= n / 100) * 100) for n in (5,10,15)}}


def purge(earlier, later):
    keys = pd.MultiIndex.from_frame(earlier[SIGNATURE])
    return later.loc[~pd.MultiIndex.from_frame(later[SIGNATURE]).isin(keys)]


def folds(data, count):
    dates = data.listing_date.unique()
    for left, right in TimeSeriesSplit(n_splits=count).split(dates):
        fit = data.loc[data.listing_date.isin(dates[left])]
        validation = data.loc[data.listing_date.isin(dates[right])]
        yield fit, purge(fit, validation)


def estimator(name, params):
    if name == "catboost":
        return CatBoostRegressor(cat_features=CAT, random_seed=42, thread_count=2,
                                 verbose=False, allow_writing_files=False, **params)
    encoder = ColumnTransformer([("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=2), CAT)],
                                remainder="passthrough")
    if name == "xgboost":
        tree = XGBRegressor(n_jobs=2, random_state=42, tree_method="hist", **params)
    else:
        tree = LGBMRegressor(n_jobs=2, random_state=42, verbosity=-1, subsample_freq=1, **params)
    return make_pipeline(encoder, tree)


def config(trial, name):
    rounds = trial.suggest_int("rounds", 120, 420 if name != "catboost" else 280, step=20)
    params = {"learning_rate":trial.suggest_float("learning_rate", .035,.22,log=True)}
    if name == "catboost":
        params.update(iterations=rounds, depth=trial.suggest_int("depth",4,6),
                      l2_leaf_reg=trial.suggest_float("l2_leaf_reg",1,18,log=True))
    else:
        params.update(n_estimators=rounds, max_depth=trial.suggest_int("depth",4,10),
                      subsample=trial.suggest_float("subsample",.70,1),
                      colsample_bytree=trial.suggest_float("colsample",.65,1),
                      reg_lambda=trial.suggest_float("l2",.1,12,log=True))
        if name == "lightgbm":
            params.update(num_leaves=trial.suggest_int("leaves",15,55),
                          min_child_samples=trial.suggest_int("min_child_samples",8,35))
        else:
            params.update(min_child_weight=trial.suggest_float("min_child_weight",1,12,log=True))
    return params, trial.suggest_categorical("target", ["raw","log"]), trial.suggest_categorical("mileage_per_year",[False,True])


def fit_base(data, name, settings):
    params, target, engineered = settings
    price = np.log(data.price) if target == "log" else data.price
    return estimator(name, params).fit(feature_frame(data, engineered), price)


def base_predict(model, data, settings):
    values = model.predict(feature_frame(data, settings[2]))
    return np.exp(values) if settings[1] == "log" else values


def develop(data, trials):
    splits = list(folds(data, 3))
    fitted = {}
    oof = []
    history = {}
    for name in NAMES:
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
        for target in ("raw","log"):
            for engineered in (False, True):
                study.enqueue_trial({"target":target,"mileage_per_year":engineered})
        def objective(trial):
            settings = config(trial,name)
            predictions = [base_predict(fit_base(fit,name,settings),check,settings) for fit,check in splits]
            trial.set_user_attr("metrics",metrics(np.concatenate([b.price for _,b in splits]),np.concatenate(predictions)))
            return trial.user_attrs["metrics"]["mae"]
        study.optimize(objective,n_trials=trials)
        from optuna.trial import FixedTrial
        settings = config(FixedTrial(study.best_params),name)
        fitted[name] = (fit_base(data,name,settings),settings)
        oof.append(np.concatenate([base_predict(fit_base(fit,name,settings),check,settings) for fit,check in splits]))
        history[name] = [{"params":t.params,"metrics":t.user_attrs["metrics"]} for t in study.trials]
    oof = np.column_stack(oof)
    actual = np.concatenate([b.price for _,b in splits])
    starts = np.full(len(NAMES),1/len(NAMES))
    result = minimize(lambda weight: np.mean(abs(actual - oof @ weight)),starts,
                      method="SLSQP",bounds=[(0,1)]*len(starts),constraints={"type":"eq","fun":lambda w:w.sum()-1})
    weights = result.x if result.success else starts
    stack = Ridge(alpha=100,positive=True).fit(oof,actual)
    return Challenger(fitted,weights,stack),history


def calibration_split(data):
    dates = data.listing_date.unique()
    edge = dates[max(1,int(.83*len(dates)))]
    fit = data.loc[data.listing_date.lt(edge)]
    calibration = purge(fit,data.loc[data.listing_date.ge(edge)])
    if len(calibration) < 20:
        raise ValueError("Insufficient independent calibration records")
    return fit,calibration


def interval_models(fit, calibration):
    models = []
    for quantile in (.1,.9):
        model = CatBoostRegressor(cat_features=CAT, iterations=250, depth=5,learning_rate=.09,
               thread_count=2,random_seed=42,verbose=False,allow_writing_files=False,
               loss_function=f"Quantile:alpha={quantile}")
        models.append(model.fit(feature_frame(fit),fit.price))
    bounds = interval_bounds(models,calibration)
    return models,conformal_adjustment(calibration.price,*bounds)


def interval_bounds(models,data):
    return np.sort(np.vstack([model.predict(feature_frame(data),thread_count=2) for model in models]),axis=0)


def interval_metrics(actual, bounds, adjustment):
    lower,upper = bounds
    # For negative corrections, cap contraction at half the original width.
    delta = np.maximum(adjustment,-(upper-lower)/2)
    lower = np.maximum(0,lower-delta)
    upper = np.maximum(lower,upper+delta)
    return {"coverage":float(np.mean((actual>=lower)&(actual<=upper))),
            "width":float(np.mean(upper-lower))}


def run(trials):
    if trials < 4:
        raise ValueError("Use at least four trials to evaluate every target/feature combination")
    legacy = json.loads(Path("artifacts/experiment.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(CLEANED,parse_dates=["listing_date"])
    data = raw.loc[raw.listing_date.lt(legacy["cutoff"])].copy()
    old = pd.read_csv("artifacts/holdout.csv")
    benchmark = metrics(old.actual,old.predicted)
    del old
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    outputs = []
    diagnostics = []
    for number,(prior,check) in enumerate(folds(data,5),1):
        fit,calibration = calibration_split(prior)
        check = purge(prior,check)
        predictor,history = develop(fit,trials)
        legacy_setup = (legacy["models"][legacy["selected"]]["fit_params"],"raw",legacy["engineered"])
        baseline = fit_base(fit,"xgboost",legacy_setup)
        estimates = predictor.predictions(check)
        estimates["legacy_refit"] = base_predict(baseline,check,legacy_setup)
        quantiles,adjustment = interval_models(fit,calibration)
        bounds = interval_bounds(quantiles,check)
        outputs.append(pd.DataFrame({"actual":check.price,**estimates}))
        diagnostic = {"fold":number,"fit":len(fit),"calibration":len(calibration),"validation":len(check),
                      "start":str(check.listing_date.min().date()),"end":str(check.listing_date.max().date()),
                      "trial_history":history,"interval_raw":interval_metrics(check.price,bounds,0),
                      "interval_conformal":interval_metrics(check.price,bounds,adjustment),"adjustment":adjustment,
                      "models":{k:metrics(check.price,v) for k,v in estimates.items()}}
        diagnostics.append(diagnostic)
        print("Fold",number,{k:round(v["mae"],3) for k,v in diagnostic["models"].items()},flush=True)
    pooled = pd.concat(outputs,ignore_index=True)
    comparisons = {name:metrics(pooled.actual,pooled[name]) for name in pooled if name!="actual"}
    selected = min((n for n in comparisons if n!="legacy_refit"),key=lambda n:comparisons[n]["mae"])
    final_fit,calibration = calibration_split(data)
    candidate,history = develop(final_fit,trials)
    candidate.selected = selected
    quantiles,adjustment = interval_models(final_fit,calibration)
    candidate.background = final_fit[FEATURES].sample(5,random_state=42).reset_index(drop=True)
    example = final_fit[FEATURES].sample(30,random_state=123)
    contributions = [exact_shap(candidate, row) for _,row in example.iterrows()]
    error = max(abs(item["baseline"]+sum(item["contributions"].values())-item["prediction"]) for item in contributions)
    assert error < 1e-8
    global_values = {key:float(np.mean([abs(item["contributions"][key]) for item in contributions])) for key in FEATURES}
    OUT.mkdir(parents=True,exist_ok=True)
    joblib.dump(candidate,OUT/"challenger.joblib",compress=3)
    recovered = joblib.load(OUT/"challenger.joblib")
    np.testing.assert_allclose(candidate.predict(example),recovered.predict(example))
    for q,model in zip((.1,.9),quantiles):
        model.save_model(str(OUT/f"quantile_{q}.cbm"))
    report = {"benchmark_published_holdout":benchmark,
              "benchmark_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in Path("artifacts").iterdir() if p.is_file() and p.suffix in {".joblib",".cbm",".json",".csv"}},
              "development_records":len(data),"legacy_holdout_boundary":legacy["cutoff"],
              "mileage_grid_share":float(data.mileage.mod(11000).eq(0).mean()),
              "repeated_spec_town_share":float(data.duplicated(SIGNATURE,keep=False).mean()),
              "selected":selected,"models":comparisons,"folds":diagnostics,"trials_per_study":trials,
              "final_trial_history":history,"final_fit":len(final_fit),"final_calibration":len(calibration),
              "final_adjustment":adjustment,"global_shap":global_values,"shap_sample":len(contributions),
              "shap_max_additivity_error":error,"local_shap_example":contributions[0],
              "fresh_test":None}
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"benchmark":benchmark,"models":comparisons,"selected":selected},indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials",type=int,default=8)
    run(parser.parse_args().trials)
