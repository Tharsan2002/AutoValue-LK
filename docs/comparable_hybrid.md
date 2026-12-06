# Comparable vehicle hybrid

The ten supplied ZIP files match their extracted workspace copies. The
evaluation validates the original CSV fingerprint, disjoint row positions,
and disjoint specification groups before scoring. It uses only final_train
as the retrospective reference and the fold fitting rows as the forward
reference. Query, weight tuning, calibration, and evaluation rows are
excluded from each corresponding comparable reference.

Run `python -m ml.comparable_candidate` with the extracted package files
and the existing weighted XGBoost comparison bundle in place.
The report is saved to artifacts/comparable_hybrid/evaluation.json.

The packaged and comparison prediction paths agreed exactly. Recomputed
retrospective R² was 0.936816, MAE 4.275 and MAPE 12.85%. These differ
slightly from the package report. The evaluation records each difference.

Weights were chosen before scoring evaluation rows by maximizing the sum
of within-5%, within-10% and within-15% rates. The R² floor is 0.94 when
the existing blend meets it on tuning rows, and the existing blend's
tuning R² otherwise. The retrospective hybrid share was 48%. On the
same 2,048 already inspected rows, R² increased from 0.94685 to 0.94878.
On four grouped forward folds totaling 2,966 rows, the mixed approach
improved within-10% from 43.93% to 46.06%, but MAPE increased from
26.75% to 31.49%. No fresh independent sample was available.

Scaled split conformal intervals for the mixed approach had 79.57%
coverage at 80% nominal and mean width 33.78 source units. Relative
residual quantiles came from date blocks excluded from model fitting
and weight selection. These are experimental interval results.

Native XGBoost TreeSHAP explains the tree estimate. The comparable
adjustment is a separate term, with a support count and weighted median
estimate. Their sum reconciles to the hybrid prediction. The API serves
the original point and interval models. An optional historical summary
uses training-period asking-price quartiles for at least three listings
matching brand, model, fuel and transmission. It is shown separately
on the existing prediction card. The full offline hybrid requires seven
additional original fields and was not selected for release.
