# AutoValue LK API

Interactive Swagger is available at `/docs`, ReDoc at `/redoc` and
the generated contract at `/openapi.json`. Versioned JSON endpoints
are under `/api/v1`.

| Method | Endpoint | Contract |
| --- | --- | --- |
| GET | /health | Readiness. Returns 503 if artifacts failed to load. |
| GET | /overview | Dataset, selected model and listing counts. |
| GET | /metadata | Model fields, categories, ranges and price unit. |
| GET | /vehicles/brands | Supported training brands. |
| GET | /vehicles/models | Required brand query. Returns supported models. |
| GET | /vehicles/options | Required brand and model. Returns observed fuel and gearbox combinations. |
| POST | /predict | Vehicle fields plus optional include_explanation. |
| POST | /explain | Same vehicle schema. Always attempts local SHAP. |
| POST | /analyze-price | Prediction fields plus positive asking_price in the reported price unit. |
| POST | /compare | First and second vehicle objects with optional include_explanation. |
| POST | /what-if | One vehicle and one to five partial changes. |
| GET | /market-insights | Filterable historical listing aggregates. |
| GET | /model-performance | Saved experiment results, holdout sample and interval diagnostics. |
| GET | /model-information | Dataset provenance, model settings and limitations. |
| GET | /explainability/global | Ranked mean absolute SHAP effects and additivity error. |

See [frontend integration](frontend_integration.md) for rendering guidance.

