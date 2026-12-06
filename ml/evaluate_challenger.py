"""Evaluate frozen production and challenger models once on fresh dated data."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from ml.challenger import OUT, interval_bounds, interval_metrics, metrics, purge
from ml.features import feature_frame
from ml.preprocessing import CLEANED, clean


def evaluate(path):
    report = json.loads((OUT/"evaluation.json").read_text(encoding="utf-8"))
    production = json.loads(Path("artifacts/experiment.json").read_text(encoding="utf-8"))
    dataset = production["dataset"]
    fresh,audit = clean(path,dataset["price_multiplier"])
    old = pd.read_csv(CLEANED,parse_dates=["listing_date"])
    if fresh.listing_date.min() <= old.listing_date.max():
        raise ValueError("Fresh records must all postdate the original dataset")
    fresh = purge(old,fresh)
    if len(fresh) == 0:
        raise ValueError("No independent records remain after the relisting screen")
    model = joblib.load(OUT/"challenger.joblib")
    legacy = joblib.load("artifacts/point.joblib")
    old_point = legacy.predict(feature_frame(fresh,production["engineered"]))
    new_point = model.predict(fresh)
    old_bounds = np.sort(np.vstack([CatBoostRegressor().load_model(f"artifacts/quantile_{q}.cbm")
                              .predict(feature_frame(fresh,production["engineered"]),thread_count=2) for q in (.1,.9)]),axis=0)
    quantiles = [CatBoostRegressor().load_model(str(OUT/f"quantile_{q}.cbm")) for q in (.1,.9)]
    result = {
        "sha256":audit["sha256"],"rows":len(fresh),"date_range":audit["period"],
        "production":metrics(fresh.price,old_point),"challenger":metrics(fresh.price,new_point),
        "production_interval":interval_metrics(fresh.price,old_bounds,0),
        "challenger_interval":interval_metrics(fresh.price,interval_bounds(quantiles,fresh),report["final_adjustment"]),
    }
    delta = fresh.assign(delta=np.abs(fresh.price-new_point)-np.abs(fresh.price-old_point))
    daily = delta.groupby("listing_date").delta.agg(["sum","count"]).to_numpy()
    if len(daily) >= 5:
        indexes = np.random.default_rng(42).integers(0,len(daily),size=(2000,len(daily)))
        sample = daily[indexes].sum(axis=1)
        result["paired_mae_change_bootstrap_95_ci"] = np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist()
    output = OUT/"fresh_evaluation.json"
    with output.open("x",encoding="utf-8") as target:
        json.dump(result,target,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv",type=Path)
    evaluate(parser.parse_args().csv)

