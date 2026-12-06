import logging
import os
import re
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from backend.schemas import (AskingPrice, AskingResult, Comparison, ComparisonResult,
                             Prediction, PredictionRequest, WhatIf, WhatIfResult)
from ml.market_analysis import summarize
from ml.predict import Predictor
from ml.preprocessing import CLEANED, normalize


def cors_origins(value: str) -> list[str]:
    origins = []
    for entry in value.split(","):
        origin = entry.strip()
        if not origin:
            continue
        try:
            url = urlsplit(origin)
            port = url.port
            host = url.hostname
            if (url.scheme not in {"http", "https"} or not host
                    or not re.fullmatch(r"(?:[a-zA-Z0-9.-]+|\[[a-fA-F0-9:.]+\])(?::[0-9]+)?", url.netloc)
                    or url.path or any(char.isspace() or char in "?#" for char in origin)):
                raise ValueError
        except ValueError as exc:
            raise ValueError("AUTOVALUE_CORS_ORIGINS must contain exact HTTP(S) origins") from exc
        host = f"[{host}]" if ":" in host else host
        default_port = 443 if url.scheme == "https" else 80
        suffix = f":{port}" if port is not None and port != default_port else ""
        origins.append(f"{url.scheme}://{host}{suffix}")
    return origins


def create_app(artifact_dir=None, cleaned_path=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        try:
            app.state.predictor = Predictor(artifact_dir or os.getenv("AUTOVALUE_ARTIFACTS", "artifacts"),
                                            cleaned_path or os.getenv("AUTOVALUE_CLEANED", str(CLEANED)))
        except Exception:
            logging.getLogger(__name__).exception("AutoValue LK artifacts failed to load")
        yield

    app = FastAPI(title="AutoValue LK", version="1.0.0", lifespan=lifespan)
    origins = os.getenv("AUTOVALUE_CORS_ORIGINS", "http://localhost:5173")
    app.add_middleware(CORSMiddleware, allow_origins=cors_origins(origins),
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    prefix = "/api/v1"

    @app.get("/", include_in_schema=False)
    def index(request: Request):
        return RedirectResponse(request.url_for("swagger_ui_html"))

    def service(request):
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, "Valuation artifacts are unavailable")
        return predictor

    def infer(request, vehicle, explain):
        try:
            return service(request).predict(vehicle, explain)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            logging.getLogger(__name__).exception("Prediction failed")
            raise HTTPException(500, "Prediction could not be calculated") from exc

    @app.get(prefix + "/health")
    def health(request: Request):
        ready = request.app.state.predictor is not None
        return JSONResponse({"status": "ready" if ready else "unavailable", "model_ready": ready},
                            status_code=200 if ready else 503)

    @app.get(prefix + "/overview")
    def overview(request: Request):
        predictor = service(request)
        return dict(dataset=predictor.experiment["dataset"], selected_model=predictor.name,
                    total=predictor.market_summary["total"], brands=predictor.market_summary["brands"],
                    models=predictor.market_summary["models"])

    @app.get(prefix + "/metadata")
    def metadata(request: Request):
        predictor = service(request)
        return dict(features=predictor.experiment["features"], ranges=predictor.ranges,
                    categorical_options=predictor.options, price_unit=predictor.unit)

    @app.get(prefix + "/vehicles/brands")
    def brands(request: Request):
        return {"brands": service(request).brands}

    @app.get(prefix + "/vehicles/models")
    def models(request: Request, brand: str):
        result = service(request).models(brand)
        if not result:
            raise HTTPException(422, "Unsupported brand")
        return {"models": result}

    @app.get(prefix + "/vehicles/options")
    def options(request: Request, brand: str, model: str):
        predictor = service(request)
        frame = predictor.support
        match = frame.loc[frame.brand.eq(normalize(brand)) & frame.model.eq(normalize(model))]
        if match.empty:
            raise HTTPException(422, "Unsupported brand and model combination")
        return dict(ranges=predictor.ranges_for(match), comparable_listings=len(match),
                    combinations=match[["fuel_type","transmission"]].drop_duplicates().to_dict("records"))

    @app.post(prefix + "/predict", response_model=Prediction)
    def predict(body: PredictionRequest, request: Request):
        return infer(request, body.model_dump(exclude={"include_explanation"}), body.include_explanation)

    @app.post(prefix + "/explain", response_model=Prediction)
    def explain(body: PredictionRequest, request: Request):
        return infer(request, body.model_dump(exclude={"include_explanation"}), True)

    @app.post(prefix + "/analyze-price", response_model=AskingResult)
    def analyze(body: AskingPrice, request: Request):
        result = infer(request, body.model_dump(exclude={"asking_price", "include_explanation"}), body.include_explanation)
        price, interval = result["predicted_price"], result["prediction_interval"]
        difference = body.asking_price - price
        status = None
        if interval["usable_for_classification"]:
            status = "below" if body.asking_price < interval["lower"] else "above" if body.asking_price > interval["upper"] else "within"
        return dict(prediction=result, asking_price=body.asking_price, absolute_difference=abs(difference),
                    percentage_difference=100*difference/price, classification=status)

    @app.post(prefix + "/compare", response_model=ComparisonResult)
    def compare(body: Comparison, request: Request):
        a = infer(request, body.first.model_dump(), body.include_explanation)
        b = infer(request, body.second.model_dump(), body.include_explanation)
        difference = b["predicted_price"] - a["predicted_price"]
        return dict(first=a, second=b, absolute_difference=abs(difference),
                    percentage_change_from_first=100*difference/a["predicted_price"],
                    specification_differences={k: [v, b["vehicle"][k]] for k,v in a["vehicle"].items()
                                               if v != b["vehicle"][k]})

    @app.post(prefix + "/what-if", response_model=WhatIfResult)
    def what_if(body: WhatIf, request: Request):
        specs = body.vehicle.model_dump()
        changes = [scenario.model_dump(exclude_none=True) for scenario in body.scenarios]
        if any(not change for change in changes):
            raise HTTPException(422, "Each scenario requires a modification")
        original = infer(request, specs, body.include_explanation)
        price = original["predicted_price"]
        results = []
        for change in changes:
            modified = infer(request, {**specs, **change}, body.include_explanation)
            delta = modified["predicted_price"] - price
            results.append(dict(prediction=modified, absolute_change=abs(delta), signed_change=delta,
                                percentage_change=100*delta/price))
        return dict(original=original, scenarios=results, interpretation="Historical model scenarios. Changes are associational.")

    @app.get(prefix + "/market-insights")
    def market(request: Request, brand: str | None = None, model: str | None = None,
               fuel_type: str | None = None, transmission: str | None = None,
               year_min: int | None = Query(None, ge=1886), year_max: int | None = Query(None, le=2025)):
        predictor = service(request)
        if year_min is not None and year_max is not None and year_min > year_max:
            raise HTTPException(422, "year_min must be no greater than year_max")
        frame = predictor.market
        filters = dict(brand=brand, model=model, fuel_type=fuel_type, transmission=transmission)
        for key, value in filters.items():
            if value is not None:
                frame = frame.loc[frame[key].eq(normalize(value))]
        if year_min is not None:
            frame = frame.loc[frame.manufacturing_year.ge(year_min)]
        if year_max is not None:
            frame = frame.loc[frame.manufacturing_year.le(year_max)]
        return dict(period=predictor.experiment["dataset"]["period"], price_unit=predictor.unit,
                    historical=True, **(predictor.market_summary if frame is predictor.market else summarize(frame)))

    @app.get(prefix + "/model-performance")
    def performance(request: Request):
        predictor = service(request)
        return {**predictor.experiment, "actual_vs_predicted": predictor.holdout[["actual","predicted"]]
                .sample(n=min(200,len(predictor.holdout)), random_state=42).to_dict("records")}

    @app.get(prefix + "/model-information")
    def information(request: Request):
        predictor = service(request)
        info = predictor.experiment
        return dict(dataset=info["dataset"], selected=info["selected"], features=info["features"],
                    fitted_parameters=info["models"][info["selected"]]["fit_params"],
                    methodology="Five forward validation folds. Select by validation MAE before holdout evaluation.",
                    limitations=["Short historical coverage", "Sparse brand and model categories",
                                 "Mileage is discretized", "Listing prices are seller asking prices"],
                    dataset_publication_url=os.getenv("AUTOVALUE_DATASET_URL") or None)

    @app.get(prefix + "/explainability/global")
    def global_explain(request: Request):
        return service(request).global_shap

    return app


app = create_app()
