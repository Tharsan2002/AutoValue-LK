# React integration

Local origin: `http://localhost:8000`. Read `/openapi.json` or `/docs` for
request and response schemas. Set `AUTOVALUE_CORS_ORIGINS` to a comma-separated
list of permitted origins. The deployed origin is pending.

| Future page | Requests relative to /api/v1 |
| --- | --- |
| Home | GET /health, GET /overview |
| Valuation | GET /metadata, /vehicles/brands, /vehicles/models?brand=…, /vehicles/options?brand=…&model=… |
| Valuation results | POST /predict, /explain, /analyze-price, /what-if |
| Comparison | POST /compare |
| Market | GET /market-insights with optional brand, model, fuel_type, transmission, year_min, year_max |
| Methodology | GET /model-performance, /model-information, /explainability/global |

For a vehicle form, load brands, then models for the selected brand, then
supported fuel and transmission combinations. Clear dependent selections
when the parent changes. Submit brand, model, manufacturing_year, mileage,
engine_capacity, fuel_type and transmission. `include_explanation` defaults
to true for valuation and comparison and false for what-if.

Price output has `price_unit` and nullable `currency`. Show unverified source
units explicitly. Plot interval lower and upper values with observed coverage.
Suppress range classifications when `usable_for_classification` is false.
Set the SHAP waterfall start to `baseline_value`, then add signed contributions.
Label price-unit scale and omit a waterfall if the explanation is absent.

Asking price uses the prediction's price unit. Percentage difference is
100 × (asking price − prediction) / prediction. Comparison divides the
signed second-minus-first difference by the first prediction. What-if accepts
up to five partial specification changes and references the original
prediction. Market groups provide counts and medians for each category.
Market histogram entries include the lower bound, upper bound and count.

Use the structured response `detail` field for errors. HTTP 422 indicates
invalid input, 503 indicates unavailable artifacts, and 500 indicates
prediction failure. The schema at `/openapi.json` can generate TypeScript types.

