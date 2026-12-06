import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from ml.features import feature_frame, chronological_split
from ml.preprocessing import clean, FEATURES


@pytest.fixture(scope="module")
def dataset():
    return clean(Path("car_price_dataset.csv"))


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/health").status_code == 200
        yield client


@pytest.fixture(scope="module")
def vehicle(client):
    frame = client.app.state.predictor.support
    row = frame.loc[frame.brand.eq("TOYOTA") & frame.model.eq("AQUA"), FEATURES].iloc[0]
    return row.to_dict()


def test_cleaning(dataset):
    frame, audit = dataset
    assert len(frame) == 9770
    assert audit["removed_duplicates"] == 18
    assert audit["removed_invalid"] == 0
    assert not frame.duplicated().any()
    assert frame.price.gt(0).all()


def test_features_and_holdout(dataset):
    frame, _ = dataset
    train, later, cutoff, removed = chronological_split(frame)
    assert train.listing_date.max() < cutoff <= later.listing_date.min()
    assert removed > 0
    assert list(feature_frame(train)) == FEATURES
    assert feature_frame(train, True).mileage_per_year.ge(0).all()


@pytest.mark.parametrize(("setting", "origin", "allowed"), [
    (None, "http://localhost:5173", True),
    (" https://review.example:443 , http://localhost:5173 ", "https://review.example", True),
    ("https://review.example", "https://other.example", False),
    ("", "http://localhost:5173", False),
])
def test_configured_cors(monkeypatch, setting, origin, allowed):
    if setting is None:
        monkeypatch.delenv("AUTOVALUE_CORS_ORIGINS", raising=False)
    else:
        monkeypatch.setenv("AUTOVALUE_CORS_ORIGINS", setting)
    response = TestClient(create_app()).options("/api/v1/predict", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST",
    })
    assert response.status_code == (200 if allowed else 400)
    assert response.headers.get("access-control-allow-origin") == (origin if allowed else None)


@pytest.mark.parametrize("malformed", [
    "*", "https://*.example", "https://example.test/path", "https://example.test?",
    "https://user@example.test", "https://example.test:bad", "https://[::1]extra",
])
def test_invalid_cors_configuration(monkeypatch, malformed):
    monkeypatch.setenv("AUTOVALUE_CORS_ORIGINS", malformed)
    with pytest.raises(ValueError, match="AUTOVALUE_CORS_ORIGINS"):
        create_app()


def test_missing_artifacts(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/v1/health").status_code == 503
        assert client.get("/api/v1/metadata").status_code == 503


def test_prediction_and_shap(client, vehicle):
    path = "/api/v1/predict"
    response = client.post(path, json=vehicle)
    assert response.status_code == 200, response.text
    value = response.json()
    rel = client.post(path, json={**vehicle, "include_explanation": False}).json()
    assert value["predicted_price"] == rel["predicted_price"] > 0
    assert value["prediction_interval"]["lower"] <= value["prediction_interval"]["upper"]
    explain = value["explanation"]
    assert explain["additive"]
    assert set(FEATURES) <= {c["feature"] for c in explain["contributions"]}
    assert explain["baseline_value"] + sum(c["contribution"] for c in explain["contributions"]) == pytest.approx(value["predicted_price"], rel=1e-4)


@pytest.mark.parametrize("changes", [{"mileage": -10}, {"manufacturing_year": 2030},
                                      {"brand": "unseen"}, {"model": "wrong-model"},
                                      {"fuel_type": "unobserved"}])
def test_invalid_vehicle(client, vehicle, changes):
    assert client.post("/api/v1/predict", json={**vehicle, **changes}).status_code == 422


def test_analysis_comparison_scenario(client, vehicle):
    root = "/api/v1/"
    price = client.post(root + "analyze-price", json={**vehicle, "asking_price": 99, "include_explanation": False}).json()
    estimate = price["prediction"]["predicted_price"]
    assert price["absolute_difference"] == pytest.approx(abs(99 - estimate))
    assert price["percentage_difference"] == pytest.approx(100 * (99 - estimate) / estimate)
    comp = client.post(root + "compare", json={"first": vehicle, "second": vehicle, "include_explanation": False}).json()
    assert comp["absolute_difference"] == 0
    altered = client.post(root + "what-if", json={"vehicle": vehicle, "scenarios": [{"mileage": 110000}]})
    assert altered.status_code == 200, altered.text
    assert altered.json()["scenarios"][0]["prediction"]["vehicle"]["mileage"] == 110000


@pytest.mark.parametrize("path", ["overview", "metadata", "vehicles/brands", "vehicles/models?brand=Toyota",
                                  "vehicles/options?brand=Toyota&model=Aqua", "market-insights",
                                  "model-performance", "model-information", "explainability/global"])
def test_routes(client, path):
    assert client.get("/api/v1/" + path).status_code == 200


def test_root_redirects_to_swagger(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == str(client.base_url) + "/docs"
    assert client.get("/").status_code == 200


def test_market_and_openapi(client):
    assert client.get("/api/v1/market-insights?brand=Toyota").json()["total"] < 9770
    assert client.get("/api/v1/market-insights?brand=missing").json()["total"] == 0
    assert client.get("/docs").status_code == client.get("/redoc").status_code == 200
    assert len(client.get("/openapi.json").json()["paths"]) == 15


def test_historical_comparables_exclude_holdout(client, vehicle, dataset):
    frame, _ = dataset
    train, _, _, _ = chronological_split(frame)
    keys = ["brand", "model", "fuel_type", "transmission"]
    matches = train.loc[(train[keys] == [vehicle[key] for key in keys]).all(axis=1)]
    result = client.post("/api/v1/predict", json=vehicle).json()
    summary = result["data_support"]["historical_asking_prices"]
    assert summary["n"] == len(matches)
    assert summary["median"] == pytest.approx(matches.price.median())
    assert summary["lower_quartile"] == pytest.approx(matches.price.quantile(.25))
    assert summary["upper_quartile"] == pytest.approx(matches.price.quantile(.75))
