"""Persistable predictions, split conformal scoring and model-agnostic SHAP."""
from math import comb, ceil

import numpy as np
import pandas as pd

from ml.features import feature_frame
from ml.preprocessing import FEATURES


class Challenger:
    def __init__(self, fitted, weights, stack):
        self.fitted = fitted
        self.weights = weights
        self.stack = stack

    def predictions(self, frame):
        result = {}
        for name,(model,(_,target,engineered)) in self.fitted.items():
            raw = model.predict(feature_frame(frame,engineered))
            result[name] = np.exp(raw) if target == "log" else raw
        matrix = np.column_stack(list(result.values()))
        return {**result,"weighted":matrix @ self.weights,"stacked":self.stack.predict(matrix)}

    def predict(self, frame):
        return self.predictions(frame)[self.selected]


def conformal_adjustment(actual,lower,upper,coverage=.8):
    scores = np.sort(np.maximum(lower - np.asarray(actual),np.asarray(actual) - upper))
    rank = ceil((len(scores)+1)*coverage)
    if not 1 <= rank <= len(scores):
        raise ValueError("Calibration set cannot estimate the requested conformal quantile")
    return float(scores[rank-1])


def exact_shap(model, row):
    """Exact interventional Shapley values with the stored empirical background."""
    n = len(FEATURES)
    draws = len(model.background)
    masks = np.arange(2**n)[:,None] & (1 << np.arange(n)) != 0
    batches = {}
    for index,name in enumerate(FEATURES):
        background = np.tile(model.background[name].to_numpy(),len(masks))
        batches[name] = np.where(np.repeat(masks[:,index],draws),row[name],background)
    values = np.asarray(model.predict(pd.DataFrame(batches))).reshape(-1,draws).mean(axis=1)
    contributions = {}
    for index,name in enumerate(FEATURES):
        effect = 0.
        for mask in range(2**n):
            if not masks[mask,index]:
                size = int(masks[mask].sum())
                effect += (values[mask | (1 << index)]-values[mask]) / (n*comb(n-1,size))
        contributions[name] = float(effect)
    return {"baseline":float(values[0]),"prediction":float(values[-1]),"contributions":contributions}

