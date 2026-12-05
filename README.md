# AutoValue LK

Explainable historical vehicle listing valuation and market analysis for Sri
Lanka. Built for CM3720 using a reusable Python ML pipeline and a FastAPI backend.

Buyers and sellers can compare an asking price with a fitted estimate, inspect
the prediction interval and SHAP contributions, compare vehicles, and explore
historical market groups. The market data cover December 2024 to February 2025.

## Dataset and method

The candidate source is [Prasad Nirmal's Kaggle dataset](https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset).
See the [dataset card](data/DATA_CARD.md) for fields and limitations, and
the [model card](docs/model_card.md) for measured results.
The dataset publication link, public repository link and live deployment
URL are pending. The supplied CSV and data-bearing artifacts are kept local.

The workflow compares Linear Regression, Random Forest, XGBoost and CatBoost.
Optuna tunes the ensembles using chronological validation MAE. The selected
model is evaluated on later listings. Separate CatBoost quantile models
provide a nominal 80% interval, and SHAP decomposes the point estimate.
See the [methodology](docs/ml_methodology.md).

```text
Local CSV -> cleaning -> temporal validation and holdout -> serialized artifacts
                                                     -> figures and notebooks
Artifacts + local cleaned CSV -> FastAPI -> JSON / OpenAPI
```

## Verified local results

XGBoost was selected with forward-validation MAE 6.181. Its holdout MAE
was 5.240, RMSE 14.138, R? 0.891 and MAPE 13.42%. The error values use
source price units. The nominal 80% interval achieved 74.987% coverage, so
asking-price range classifications are disabled. See the model card for
all models, settings, and interval diagnostics.

The 20-test suite passed. A real localhost Uvicorn session served readiness,
a prediction with additive SHAP, and Swagger with HTTP 200. Nine notebooks
have executed outputs. Generated figures and artifacts stay local.

## Local setup and training

Use Python 3.11 and keep the original CSV at the repository root, or supply
its location with `python -m ml.preprocessing --input PATH`.

```powershell
py -3.11 -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -r requirements-dev.txt
python -m ml.preprocessing
python -m ml.report --eda
python -m ml.train --trials 8
python -m ml.report
python -m pytest -q
python -m ml.benchmark
python -m ipykernel install --sys-prefix
python -m ml.notebooks --execute
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

On macOS and Linux, create the virtual environment with `python3.11`
and activate it with `source .venv/bin/activate`. The installed local
Windows environment can be used without activation by invoking
`.venv/Scripts/python.exe`.

Swagger is at http://127.0.0.1:8000/docs and ReDoc is at
http://127.0.0.1:8000/redoc. Start with `GET /api/v1/health`, then use the
vehicle options endpoints to construct a request. Consult
[API documentation](docs/api_documentation.md) and
[frontend integration](docs/frontend_integration.md).

## Deployment

Consult the [Render guide](docs/deployment_guide.md). Startup loads the
models and data once. Future work includes broader date coverage, reliable
odometer metadata and a frontend that consumes the OpenAPI specification.

## References

- [Kaggle dataset candidate](https://www.kaggle.com/datasets/prasadnirmal/srilankan-second-vehiclecar-price-dataset)
- [CatBoost paper](https://papers.nips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)
- [XGBoost paper](https://doi.org/10.1145/2939672.2939785)
- [SHAP paper](https://papers.nips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
- [Optuna paper](https://doi.org/10.1145/3292500.3330701)

