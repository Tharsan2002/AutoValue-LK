import json
import math
from pathlib import Path

import catboost
import joblib
import pandas as pd

from ml.explain import local_explanation
from ml.features import vehicle_frame
from ml.market_analysis import summarize
from ml.preprocessing import CAT, CLEANED, NUM, normalize


class Predictor:
    def __init__(self, directory, cleaned=CLEANED):
        directory = Path(directory)
        self.directory = directory
        self.experiment = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
        self.name = self.experiment["selected"]
        self.unit = self.experiment["dataset"]["unit"]
        self.point = (catboost.CatBoostRegressor().load_model(str(directory / "point.cbm"))
                      if self.name == "catboost" else joblib.load(directory / "point.joblib"))
        self.quantiles = [catboost.CatBoostRegressor().load_model(str(directory / f"quantile_{q}.cbm"))
                          for q in (.1, .9)]
        self.support = pd.read_csv(directory / "support.csv")
        self.market = pd.read_csv(cleaned)
        self.market_summary = summarize(self.market)
        self.comparable_prices = {}
        cutoff = self.experiment.get("cutoff")
        if cutoff and "listing_date" in self.market:
            history = self.market.loc[self.market.listing_date.lt(cutoff)]
            if len(history) == self.experiment.get("training_rows"):
                keys = ["brand", "model", "fuel_type", "transmission"]
                for key, rows in history.groupby(keys):
                    prices = rows.price
                    if len(prices) >= 3:
                        self.comparable_prices[key] = dict(n=len(prices), median=float(prices.median()),
                                                           lower_quartile=float(prices.quantile(.25)),
                                                           upper_quartile=float(prices.quantile(.75)))
        self.holdout = pd.read_csv(directory / "holdout.csv")
        self.global_shap = json.loads((directory / "global_shap.json").read_text(encoding="utf-8"))
        self.brands = sorted(self.support.brand.unique().tolist())
        self.options = {col: sorted(self.support[col].unique().tolist()) for col in CAT}
        self.ranges = self.ranges_for(self.support)

    @staticmethod
    def ranges_for(frame):
        return {col: dict(min=float(frame[col].min()), max=float(frame[col].max())) for col in NUM}

    def models(self, brand):
        return sorted(self.support.loc[self.support.brand.eq(normalize(brand)), "model"].unique().tolist())

    def predict(self, specs, explain=True):
        x = vehicle_frame(specs, self.experiment["engineered"])
        vehicle = {key: x.iloc[0][key].item() if hasattr(x.iloc[0][key], "item") else x.iloc[0][key]
                   for key in CAT + NUM}
        pair = self.support.loc[self.support.brand.eq(vehicle["brand"]) & self.support.model.eq(vehicle["model"])]
        if pair.empty:
            raise ValueError("Unsupported brand and model combination")
        comparable = pair.loc[pair.fuel_type.eq(vehicle["fuel_type"]) & pair.transmission.eq(vehicle["transmission"])]
        if comparable.empty:
            raise ValueError("Fuel type and transmission combination was not observed for this brand and model")
        for name, limits in self.ranges.items():
            if not limits["min"] <= vehicle[name] <= limits["max"]:
                raise ValueError(f"{name} is outside the supported range {limits['min']} to {limits['max']}")
        warnings = ["Estimate of historical listing prices. SHAP contributions describe model associations."]
        matching = len(comparable)
        if matching < 10:
            warnings.append("Few comparable listings were observed during training.")
        for name, limits in self.ranges_for(comparable).items():
            if not limits["min"] <= vehicle[name] <= limits["max"]:
                warnings.append(f"{name} lies outside the observed range for comparable listings.")
        options = {}
        if self.name == "catboost":
            options["thread_count"] = 2
        price = float(self.point.predict(x, **options)[0])
        if not math.isfinite(price) or price <= 0:
            raise ArithmeticError("The fitted model did not produce a positive finite estimate")
        lower, upper = sorted(float(m.predict(x, thread_count=2)[0]) for m in self.quantiles)
        coverage = self.experiment["intervals"]["empirical_coverage"]
        usable = coverage >= .75
        if not usable:
            warnings.append("Observed holdout coverage was below 75%. Range classification is unavailable.")
        if self.unit != "LKR":
            warnings.append("The source-to-LKR conversion is unverified. All monetary values use raw dataset units.")
        explanation = None
        if explain:
            try:
                explanation = local_explanation(self.point, self.name, x, price, self.unit)
            except Exception:
                import logging
                logging.getLogger(__name__).exception("SHAP calculation failed")
                warnings.append("SHAP explanation is temporarily unavailable.")
        historical = self.comparable_prices.get(tuple(vehicle[key] for key in
                                                ("brand", "model", "fuel_type", "transmission")))
        support = dict(comparable_listings=matching)
        if historical is not None:
            support["historical_asking_prices"] = historical
        return dict(predicted_price=price, currency="LKR" if self.unit == "LKR" else None, price_unit=self.unit,
                    vehicle=vehicle, prediction_interval=dict(lower=max(0, lower), upper=max(0, upper),
                    nominal_coverage=.8, empirical_coverage=coverage, usable_for_classification=usable),
                    explanation=explanation, model_information=dict(selected=self.name),
                    data_support=support, warnings=warnings)
