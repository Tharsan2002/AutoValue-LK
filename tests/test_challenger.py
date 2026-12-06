import numpy as np
import pandas as pd
import pytest

from ml.challenger_model import conformal_adjustment, exact_shap
from ml.preprocessing import FEATURES


def test_conformal_exposes_finite_sample_rank_and_supports_contraction():
    assert conformal_adjustment([2,3,4,5],np.zeros(4),np.full(4,9)) == -2
    with pytest.raises(ValueError):
        conformal_adjustment([1],np.array([0]),np.array([2]))


def test_exact_shap_adds_on_original_scale_for_nonlinear_model():
    class ToyModel:
        background = pd.DataFrame([{name:0 for name in FEATURES}])
        @staticmethod
        def predict(frame):
            return (1+frame.mileage)*(1+frame.engine_capacity)
    row = pd.Series({**{name:0 for name in FEATURES},"mileage":2,"engine_capacity":3})
    result = exact_shap(ToyModel(),row)
    assert result["baseline"] == 1
    assert result["prediction"] == 12
    assert sum(result["contributions"].values()) == pytest.approx(11)
    assert result["contributions"]["mileage"] == pytest.approx(5)

