# Render deployment

Train and test with Python 3.11. The running API loads the selected regressor,
two CatBoost quantile models, experiment metadata, support data, SHAP summary
and market data during lifespan startup.

1. Confirm rights to use the data and derived artifacts for hosting.
2. Run `python -m ml.bundle` after training and SHAP reporting. The command
   creates `artifacts/autovalue-render.zip` and prints its SHA-256 digest.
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


## Local benchmark

The selected model's local Windows run had a median inference time of 8.75 ms
without SHAP and 15.43 ms with SHAP over 30 warm calls each. Resident memory
after the benchmark was approximately 266 MiB. The complete ZIP was about
1.08 MiB. Measure startup and peak RSS on the chosen Render plan before
publishing its endpoint.
