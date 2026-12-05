from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Vehicle(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    brand: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=150)
    manufacturing_year: int = Field(ge=1886, le=2025)
    mileage: float = Field(ge=0)
    engine_capacity: float = Field(ge=0)
    fuel_type: str = Field(min_length=1, max_length=40)
    transmission: str = Field(min_length=1, max_length=40)


class PredictionRequest(Vehicle):
    include_explanation: bool = True


class AskingPrice(PredictionRequest):
    asking_price: float = Field(gt=0)


class Comparison(BaseModel):
    first: Vehicle
    second: Vehicle
    include_explanation: bool = True


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    manufacturing_year: int | None = Field(default=None, ge=1886, le=2025)
    mileage: float | None = Field(default=None, ge=0)
    engine_capacity: float | None = Field(default=None, ge=0)
    fuel_type: str | None = Field(default=None, min_length=1, max_length=40)
    transmission: str | None = Field(default=None, min_length=1, max_length=40)


class WhatIf(BaseModel):
    vehicle: Vehicle
    scenarios: list[Scenario] = Field(min_length=1, max_length=5)
    include_explanation: bool = False


class Contribution(BaseModel):
    feature: str
    display_name: str
    value: str | float | int
    contribution: float
    direction: Literal["higher", "lower", "neutral"]
    absolute_contribution: float


class Explanation(BaseModel):
    baseline_value: float
    predicted_value: float
    output_scale: str
    additive: bool
    contributions: list[Contribution]


class Interval(BaseModel):
    lower: float
    upper: float
    nominal_coverage: float
    empirical_coverage: float
    usable_for_classification: bool


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    predicted_price: float
    currency: str | None
    price_unit: str
    prediction_interval: Interval
    vehicle: Vehicle
    model_information: dict
    explanation: Explanation | None
    data_support: dict
    warnings: list[str]


class AskingResult(BaseModel):
    prediction: Prediction
    asking_price: float
    absolute_difference: float
    percentage_difference: float
    classification: Literal["below", "within", "above"] | None


class ComparisonResult(BaseModel):
    first: Prediction
    second: Prediction
    absolute_difference: float
    percentage_change_from_first: float
    specification_differences: dict


class ScenarioResult(BaseModel):
    prediction: Prediction
    absolute_change: float
    signed_change: float
    percentage_change: float


class WhatIfResult(BaseModel):
    original: Prediction
    scenarios: list[ScenarioResult]
    interpretation: str
