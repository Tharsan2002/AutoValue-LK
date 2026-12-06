"""Score frozen tolerance artifacts on an independently collected later sample."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.tolerance import Estimator, KEY, OUT, folds, score, transform


def run(path):
    report_path=OUT/"fresh_evaluation.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    source=pd.read_csv("car_price_dataset.csv")
    test=pd.read_csv(path)
    if list(source.columns[1:]) != [col for col in test if col != "Unnamed: 0"]:
        raise ValueError("Expected original listing columns in source order")
    date=pd.to_datetime(test.Date,errors="raise")
    if len(test)<2 or date.isna().any() or date.min()<=pd.to_datetime(source.Date).max():
        raise ValueError("Use a new sample with every listing dated after the original CSV")
    actual=test.Price.to_numpy(dtype=float)
    if not np.isfinite(actual).all() or (actual<=0).any():
        raise ValueError("All evaluation prices must be positive finite values in source units")
    bundle=joblib.load(OUT/"candidate.joblib")
    legacy=json.loads(Path("artifacts/experiment.json").read_text())
    with np.load("split_indices.npz",allow_pickle=False) as pack:
        allowed=pack["final_train"]
    meta=pd.DataFrame(dict(date=pd.to_datetime(source.Date),group=transform(source,False).groupby(KEY).ngroup()))
    dev=meta.loc[allowed].loc[lambda frame:frame.date.lt(legacy["cutoff"])]
    prior,_=list(folds(dev,4))[-1]
    dates=np.sort(meta.loc[prior,"date"].unique())
    fit=prior[meta.loc[prior,"date"].lt(dates[int(.8*len(dates))])]
    benchmark=Estimator("baseline",legacy["models"]["xgboost"]["fit_params"])
    benchmark.fit(source.loc[fit],source.Price.to_numpy()[fit],meta.loc[fit,"group"])
    result=dict(rows=len(test),sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                baseline=score(actual,benchmark.predict(test)),candidate=score(actual,bundle["model"].predict(test)))
    x=transform(test,False)
    lower,upper=np.sort([item.predict(x) for item in bundle["quantiles"]],axis=0)
    delta=np.maximum(bundle["delta"],-(upper-lower)/2)
    lower=np.maximum(0,lower-delta)
    upper=np.maximum(lower,upper+delta)
    result["interval"]=dict(coverage=float(np.mean((actual>=lower)&(actual<=upper))),width=float(np.mean(upper-lower)))
    with report_path.open("x") as output:
        json.dump(result,output,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("csv",type=Path)
    run(cli.parse_args().csv)
