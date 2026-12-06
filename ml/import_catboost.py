"""Audit the supplied CatBoost package without changing serving artifacts."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from ml.challenger import metrics
from ml.challenger_model import conformal_adjustment
from ml.preprocessing import COLUMNS, normalize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def splits(path, raw, features):
    with np.load(path, allow_pickle=False) as archive:
        parts = dict(archive)
    for values in parts.values():
        assert values.ndim == 1 and values.dtype.kind in "iu"
        assert np.array_equal(values, np.unique(values))
        assert values.min() >= 0 and values.max() < len(raw)
    assert np.array_equal(np.union1d(parts["train"],parts["validation"]),parts["final_train"])
    assert np.setdiff1d(parts["train"],parts["validation"]).size == len(parts["train"])
    assert np.intersect1d(parts["final_train"],parts["test"]).size == 0
    assert np.array_equal(np.union1d(parts["final_train"],parts["test"]),np.arange(len(raw)))
    keys = ["Brand","model_normalized","YOM","Engine (cc)","Millage(KM)","Gear","Fuel Type"]
    group = features.groupby(keys,sort=True,dropna=False).ngroup().to_numpy()
    dev,test = next(GroupShuffleSplit(test_size=.2,random_state=42).split(raw,groups=group))
    train,validation = next(GroupShuffleSplit(test_size=.2,random_state=43).split(dev,groups=group[dev]))
    regenerated = dict(final_train=dev,test=test,train=dev[train],validation=dev[validation])
    audit = {
        "regenerated_equals_supplied": {name: bool(np.array_equal(parts[name], value))
                                        for name,value in regenerated.items()},
        "train_validation_shared_groups": int(np.intersect1d(group[parts["train"]], group[parts["validation"]]).size),
        "fit_test_shared_groups": int(np.intersect1d(group[parts["final_train"]], group[parts["test"]]).size),
    }
    return parts,audit


def configured_cat(categorical, iterations=586, depth=8, loss="RMSE"):
    return CatBoostRegressor(iterations=iterations,depth=depth,learning_rate=.08,max_ctr_complexity=4,
                             cat_features=categorical,random_seed=42,thread_count=2,loss_function=loss,
                             verbose=False,allow_writing_files=False)


def run(package, source, output):
    production = Path("artifacts")
    legacy = json.loads((production/"experiment.json").read_text(encoding="utf-8"))
    if digest(source) != legacy["dataset"]["sha256"]:
        raise ValueError("The original CSV bytes must match the production dataset fingerprint")
    if legacy["dataset"]["price_multiplier"] is not None:
        raise ValueError("The package predicts the recorded units and requires an explicit scale adapter")
    original = pd.read_csv(source)
    meta = json.loads((package/"metrics.json").read_text(encoding="utf-8-sig"))
    spec = importlib.util.spec_from_file_location("supplied_catboost_features", package/"features.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    x = builder.features(original)[meta["columns"]]
    parts,split_audit = splits(package/"split_indices.npz",original,x)
    price = original.Price.to_numpy()
    fit,test = parts["final_train"],parts["test"]
    model_path = package/"model.cbm"
    model = CatBoostRegressor().load_model(str(model_path))
    assert model.feature_names_ == list(x)
    assert [x.columns[i] for i in model.get_cat_feature_indices()] == meta["categorical"]
    predictions = model.predict(x.iloc[test],thread_count=2)
    prediction_metrics = metrics(price[test],predictions)
    for field,key in dict(mae="mae",rmse="rmse",r2="r2",mape_percent="mape",within_10_percent="within10").items():
        np.testing.assert_allclose(prediction_metrics[field],meta["test"][key],rtol=1e-6)
    output.mkdir(parents=True,exist_ok=True)
    model.save_model(str(output/"point.cbm"))
    reloaded = CatBoostRegressor().load_model(str(output/"point.cbm"))
    np.testing.assert_array_equal(reloaded.predict(x.iloc[test],thread_count=2),predictions)
    sample = x.iloc[test].sample(200,random_state=42)
    pool = Pool(sample,cat_features=meta["categorical"])
    shap = reloaded.get_feature_importance(pool,type="ShapValues",thread_count=2)
    assert np.max(abs(shap.sum(axis=1)-reloaded.predict(pool,thread_count=2))) < 1e-8
    grouping = {"model_normalized":"Model","model_first":"Model","age":"YOM","mileage_per_year":"Millage(KM)",
                "engine_rounded":"Engine (cc)"}
    aggregated = pd.DataFrame(shap[:,:-1],columns=list(x)).rename(columns=grouping).T.groupby(level=0).sum().T
    params = legacy["models"]["xgboost"]["fit_params"]
    fit_metrics = {}
    seven = ["Brand","Model","YOM","Millage(KM)","Engine (cc)","Fuel Type","Gear"]
    # Fit the production configuration on the identical original row positions.
    public = original[seven].rename(columns=COLUMNS)
    for col in ("brand","model","fuel_type","transmission"):
        public[col] = public[col].map(normalize)
    benchmark = joblib.load(production/"point.joblib")
    benchmark.fit(public.iloc[fit],price[fit])
    fit_metrics["xgboost_api_features"] = metrics(price[test],benchmark.predict(public.iloc[test]))
    for name,cols in (("shared",list(x)),("api",seven)):
        cat = [col for col in meta["categorical"] if col in cols]
        view = x[cols]
        if name == "shared":
            regressor = make_pipeline(ColumnTransformer([("categories",OneHotEncoder(handle_unknown="ignore",min_frequency=3),cat)],
                                       remainder="passthrough"), XGBRegressor(n_jobs=2,tree_method="hist",random_state=42,**params))
        else:
            regressor = configured_cat(cat,iterations=350,depth=7)
        regressor.fit(view.iloc[fit],price[fit])
        fit_metrics[f"{'xgboost' if name=='shared' else 'catboost'}_{name}_features"] = metrics(price[test],regressor.predict(view.iloc[test]))
    train,cal = parts["train"],parts["validation"]
    quantiles = []
    for q in (.1,.9):
        quantile = configured_cat(meta["categorical"],iterations=300,depth=6,loss=f"Quantile:alpha={q}")
        quantile.fit(x.iloc[train],price[train])
        quantile.save_model(str(output/f"quantile_{q}.cbm"))
        quantiles.append(quantile)
    def bounds(rows):
        return np.sort([quantile.predict(x.iloc[rows],thread_count=2) for quantile in quantiles],axis=0)
    delta = conformal_adjustment(price[cal],*bounds(cal))
    lower,upper = bounds(test)
    def interval(amount):
        adjustment = np.maximum(amount,-(upper-lower)/2)
        lo = np.maximum(0,lower-adjustment)
        hi = np.maximum(lo,upper+adjustment)
        return {"coverage":float(np.mean((price[test]>=lo)&(price[test]<=hi))),"width":float(np.mean(hi-lo))}
    date = pd.to_datetime(original.Date)
    dates = {name:[str(date.iloc[ids].min().date()),str(date.iloc[ids].max().date())] for name,ids in parts.items()}
    report = dict(supplied_catboost=prediction_metrics, **fit_metrics,
                  split_audit=split_audit,row_counts={name:len(rows) for name,rows in parts.items()},date_ranges=dates,
                  supplied_test_within_original_training=int((date.iloc[test]<legacy["cutoff"]).sum()),
                  price_unit="source_price_units",raw_interval=interval(0),conformal_interval=interval(delta),
                  adjustment=delta,global_mean_abs_shap=aggregated.abs().mean().sort_values(ascending=False).to_dict(),
                  shap_rows=len(sample),shap_max_error=float(np.max(abs(shap.sum(axis=1)-reloaded.predict(pool,thread_count=2)))),
                  package_sha256=digest(model_path), production_sha256=digest(production/"point.joblib"),
                  promoted=False)
    (output/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--package",type=Path,default=Path("."))
    parser.add_argument("--source",type=Path,default=Path("car_price_dataset.csv"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/supplied_catboost"))
    args = parser.parse_args()
    run(args.package,args.source,args.output)

