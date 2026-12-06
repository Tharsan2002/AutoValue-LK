# Challenger experiment

The running API continues to serve the original XGBoost model and interval
models. The previously inspected 1,963-row holdout provides historical
context only. No independent labeled listings after the original period
were available in the workspace.

## Tuning and selection

Use the 7,747 listings dated before the original holdout boundary of
2025-02-02. Each of five outer forward folds uses earlier dates for model
development and a later block for evaluation. The most recent portion of
each outer training block is reserved for conformal calibration. Optuna
scores only three inner forward folds from the earlier fitting block.
The reported validation metrics pool predictions across all five outer
blocks. Select by pooled MAE and inspect R², RMSE, MAPE, median absolute
error, and the percentage of predictions within 5%, 10%, and 15%.

Each Optuna study explores raw and natural-log targets with and without
mileage per year. Log predictions are exponentiated before computing
original-scale errors. Log training emphasizes relative errors, so
performance can shift between low- and high-price listings.

CatBoost uses native categorical fields. XGBoost and LightGBM use
fold-local one-hot encoding. The weighted ensemble estimates nonnegative
weights whose sum is one by minimizing MAE on inner out-of-fold predictions.
The stacker fits a nonnegative-coefficient ridge model on those same
out-of-fold predictions. The outer blocks are excluded when choosing base
settings, weights and stacking coefficients.

The price-independent relisting signature matches specifications and town,
without using the target. It is a conservative screen because mileage is
reported in 11,000 km increments and multiple distinct vehicles can match.
There are no vehicle identifiers to confirm relisting identity. The original
production configuration is refitted on the same outer fitting blocks
for a paired development comparison. Its hyperparameters were chosen on a
previous experiment within this historical dataset, so this comparison is
diagnostic. A fresh dataset is required for an unbiased promotion decision.

## Conformal prediction and SHAP

Fit two CatBoost quantile regressors at 0.10 and 0.90. The separate
calibration block supplies signed CQR nonconformity scores. The finite-sample
rank determines a single widening or shrinking correction. Compare observed
coverage and width on each subsequent outer block. Time drift can violate
the exchangeability assumption underlying nominal conformal coverage.

The challenger computes exact interventional Shapley values across all
coalitions of the seven submitted attributes, averaging over five fixed
training-background rows. This supports transformed targets and ensembles
on the original scale. An engineered value derived from input fields
contributes through those fields. Verify that the baseline and signed
contributions sum to the prediction. Five background rows limit the
stability of the attributions.

## Reproduction and release

Install `requirements-dev.txt` and run:

```powershell
& .venv/Scripts/python.exe -m ml.challenger --trials 4
& .venv/Scripts/python.exe -m ml.challenger_audit
```

Candidate artifacts and the extended evaluation are saved under
`artifacts/challenger/`. Root production artifacts stay in place.
For a fresh, independently collected CSV with the same schema and price
scale, run the frozen comparison once:

```powershell
& .venv/Scripts/python.exe -m ml.evaluate_challenger PATH_TO_FRESH_CSV
```

Use the paired original-scale errors, day-block bootstrap uncertainty
when available, and measured interval coverage and width to assess
promotion. Preserve API payload fields, original price units, and SHAP
additivity if a future release promotes the candidate. The evaluator records
metrics without modifying the serving system.


## Measured results

The five outer validation blocks contained 6,216 evaluated rows. The
weighted ensemble had the lowest challenger MAE. The production
configuration refitted on the same folds had the lowest MAE overall.

| Model | MAE | RMSE | R² | MAPE |
| --- | ---: | ---: | ---: | ---: |
| Production XGBoost configuration, refitted | 6.583 | 18.687 | 0.830 | 16.55% |
| Weighted ensemble | 7.015 | 18.847 | 0.827 | 16.67% |
| Tuned XGBoost | 7.087 | 19.255 | 0.820 | 16.95% |
| Ridge stack | 7.270 | 18.822 | 0.828 | 17.47% |
| Tuned CatBoost | 8.134 | 19.878 | 0.808 | 18.68% |
| Tuned LightGBM | 8.273 | 21.661 | 0.772 | 18.23% |

The finalized blend weights were 70.79% XGBoost, 26.94% CatBoost and 2.27%
LightGBM. Only the LightGBM component used the log target and mileage per
year. The blend's point MAE was 3.365 on its fitting records and 6.320 on
the later calibration block. This gap can reflect overfitting and changes
in the composition of listings over time.

The conservative relisting signature flagged 226 of 1,963 historical
holdout listings with earlier matches. These matches are possible repeats.
The old holdout also had much higher MAE on unseen brand-model pairs
(12.065) than on seen pairs (4.253).

On the same validation rows, conformal calibration increased empirical
coverage from 71.36% to 80.05%. Average width increased from 22.465 to
24.978 source units. The final interval models use 5,407 fitting and
2,087 calibration listings. The final calibration adjustment was 0.6004
source units per side before enforcing ordered, nonnegative bounds.

Exact SHAP additivity error was at most 1.42e-14 across 30 sampled
explanations. Manufacture year, brand, and mileage had the largest mean
absolute contributions in that sample. The fitted artifact was reloaded
and checked for prediction parity.

The backend passed 23 tests and the frontend passed seven browser
workflows against production. The original models and benchmark files
were preserved. Independent later listings are still required to measure
fresh performance, and the validation results favor retaining production.
