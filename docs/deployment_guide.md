# Render deployment

Train and test with Python 3.11. The running API loads the selected regressor,
two CatBoost quantile models, experiment metadata, support data, SHAP summary
and market data during lifespan startup.

1. Confirm rights to use the data and derived artifacts for hosting.
2. Create a trusted ZIP with `experiment.json`, `support.csv`, `holdout.csv`,
   `global_shap.json`, the selected `point.cbm` or `point.joblib`,
   `quantile_0.1.cbm`, `quantile_0.9.cbm` and the cleaned CSV at its root.
   Host the bundle privately behind a durable HTTPS download URL.
3. Set `AUTOVALUE_BUNDLE_URL` and `AUTOVALUE_BUNDLE_SHA256` to the URL and ZIP
   digest. Only load artifacts you trained or independently trust.
4. Connect the public source repo to Render using `render.yaml`.
   Set `AUTOVALUE_CORS_ORIGINS` to your future frontend's exact origin.
5. Verify `/api/v1/health`, a real POST to `/api/v1/predict` and `/docs`
   using the assigned HTTPS host. Record that URL only after verification.

A 503 health response indicates an incomplete or incompatible bundle. Check
deployment logs and ensure the package versions match experiment metadata.
Use one worker and choose a plan with memory above observed local peak usage.
Cold startup includes package import and bundle retrieval.

