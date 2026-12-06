# Weighted XGBoost review

The archive in Downloads contains model.ubj, features.py, inference.py,
metrics.json, split_indices.npz, train.py and README.md. All seven files
match the copies at the workspace root. The importer also supports a
weighted_xgboost_candidate folder when present.

The native artifact reproduced all supplied metrics on the original
2,048 index positions and yielded identical predictions after reload.
The exact refit from the supplied recipe did not reproduce its predictions.
With four threads, the largest point difference was 17.662 source units.
The two-thread reproduction measured separately in evaluation.json
differed by up to 19.767. Treat the imported artifact and recipe refits
as distinct versions.

Both full-feature versions consume 14 original listing fields and derive
five more. Unknown categories become missing for native categorical XGBoost.
The current endpoint has seven original inputs, leaving town, leasing,
condition and equipment unavailable to these offline models. Prices and
SHAP effects remain in the original dataset units.

The retrospective blend was tuned using 6,086 fitting and 1,654 validation
rows. Weight selection favored 10% and 15% tolerance counts and MAPE under
a maximum validation R² loss of 0.02. The blend used 16% of the supplied
weighted artifact and 84% of the previous XGBoost refit when scored on the
2,048 known test records. The result is retrospective. The saved artifact
is verified for inference, with the documented training recipe mismatch
limiting conclusions about exact reproducibility.

Four additional grouped forward folds excluded both previously inspected
test sets. Each separately reserved earlier dates for fitting, blend
selection, and interval calibration. The resulting chronological validation
scored 2,966 listings. The blend averaged MAE 9.840 and MAPE 26.13%, compared
with MAE 9.906 and MAPE 24.95% for the previous configuration. Its within-10%
rate improved from 43.86% to 44.13%, while within-15% fell from 56.64% to
56.41%. This is mixed evidence. The weighted recipe used the package's
already selected settings, so the forward results are development evidence.

Split conformal calibration of relative residuals gave 79.20% aggregate
coverage at 80% nominal with mean width 31.46 source units. Native
TreeSHAP contributions for the two component predictions were combined
linearly using the selected retrospective blend weights. Across 100
records the peak additivity residual was 0.000061 source units.

Keep the original production XGBoost bundle. Verify a repeatable training
recipe and collect a later independent dataset before any promotion.
Run the comparison with `python -m ml.weighted_candidate`; measured
metrics and bundles are under artifacts/weighted_xgboost. The notebook
contains executed outputs. The API and React interface continue using
the production model and production interval artifacts.
