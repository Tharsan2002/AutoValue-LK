# Supplied CatBoost candidate

Run `python -m ml.import_catboost --package PATH` from the repository root
with the trusted extracted package. Without `--package`, the importer reads
the supplied files already at the root. The original CSV fingerprint,
column order, categorical indices and published point metrics were verified.
All prices and SHAP values use recorded dataset units.

The saved split has 6,086 training, 1,654 validation and 2,048 test records.
Training and validation combine into 7,740 point-model fitting records.
The saved positions are the source of truth. Regeneration using the
README's group description and seeds did not reproduce the arrays, although
the stated specification signature had zero groups crossing either boundary.
The test dates overlap training, and 1,648 test rows predate the production
holdout cutoff. This is a controlled comparison on the supplied split.

| Model and inputs | MAE | RMSE | R² | MAPE | Within 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supplied CatBoost, 19 model columns | 5.269 | 11.260 | 0.92083 | 15.99% | 64.36% |
| XGBoost refit, same 19 columns | 4.947 | 9.464 | 0.94407 | 14.79% | 66.50% |
| XGBoost refit, seven API inputs | 5.648 | 10.785 | 0.92737 | 16.27% | 60.89% |
| CatBoost comparison, seven API inputs | 6.154 | 12.210 | 0.90692 | 17.14% | 56.59% |

The 19 columns come from 14 original inputs plus five derived fields.
The public form does not collect town, leasing, condition, or equipment
flags. The seven-input models provide a separate comparison on the current
request schema. Keep serving the existing XGBoost artifacts.

Point predictions were exactly identical after native serialization and
reload. Native TreeSHAP additivity error was at most 3.41e-13 across 200
test records. Global SHAP sums derived contributions into their originating
attributes before computing mean magnitudes.

Two quantile models with the full supplied features were fitted only on the
6,086 training rows. The 1,654 validation rows calibrated a correction of
0.517 recorded units per side. On the 2,048 test rows coverage increased
from 73.68% to 77.49% and mean width increased from 17.67 to 18.71 recorded
units. Models and measured values are in `artifacts/supplied_catboost/`.
Production files, routes and payload schemas were preserved.

