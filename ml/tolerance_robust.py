"""Verify robust regression with a training-only intercept and Huber scale."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.tolerance import Estimator, KEY, folds, score, transform


def run():
    raw = pd.read_csv("car_price_dataset.csv")
    y = raw.Price.to_numpy()
    metadata = json.loads(Path("artifacts/experiment.json").read_text())
    with np.load("split_indices.npz", allow_pickle=False) as pack:
        permitted = pack["final_train"]
    timeline = pd.DataFrame(dict(date=pd.to_datetime(raw.Date), group=transform(raw, False).groupby(KEY).ngroup()))
    dev = timeline.loc[permitted].loc[lambda frame: frame.date.lt(metadata["cutoff"])]
    actual, predicted = [], []
    for prior, check in folds(dev, 4):
        dates = np.sort(dev.loc[prior, "date"].unique())
        fit = prior[timeline.loc[prior, "date"].lt(dates[int(len(dates)*.8)])]
        params = dict(n_estimators=200,max_depth=6,learning_rate=.1,reg_lambda=2,
                      base_score=float(np.median(y[fit])),huber_slope=10,objective="reg:pseudohubererror")
        model = Estimator("xgb_robust",params).fit(raw.loc[fit],y[fit],timeline.loc[fit,"group"])
        actual.append(y[check])
        predicted.append(model.predict(raw.loc[check]))
    result = score(np.concatenate(actual),np.concatenate(predicted))
    output = Path("artifacts/tolerance")
    output.mkdir(parents=True,exist_ok=True)
    (output/"robust_followup.json").write_text(json.dumps(result,indent=2))
    print(result)

if __name__=="__main__":
    run()
