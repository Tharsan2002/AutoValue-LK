# Tolerance-focused optimization

The original production point artifact retains SHA-256
63d26bbe3a589df90c751a36712881bae15460b2ba8b8b54b8e9b304ae31e17b.
The historical 19-feature refit is a benchmark. Both previously examined
test populations were excluded from optimization. The resulting development
pool contains 6,115 listings and the four shared forward folds evaluate
2,966 rows after screening repeat specification groups.

The inner Optuna objective combined within-10% and within-15% rates, MAPE
and a penalty for R² below 0.90. Final ranking first considered models
meeting R² 0.90. None qualified. The existing 19-feature configuration
had the best composite and within-10% performance. The log XGBoost was
the strongest new configuration by the composite and gave the lowest
MAPE, with fewer predictions within both requested tolerances.
The short search used three trials per tunable family per outer fold,
so these measurements do not establish an upper performance bound.

The enhanced features added normalized model suffixes, brand-model
interactions, age bands, mileage-age interaction, engine bands, and
hierarchically shrunk comparable prices. Target features for fitting
rows used strictly earlier dates and excluded the current day's groups.
Age and annual mileage use the historical 2025 reference. The collection
window does not support estimating depreciation over multiple years.
Model suffixes are text proxies for trim. The current API collects seven
inputs, so the full experiment's 14 original inputs require a separate
serving decision before promotion.

The cheapest quartile had 46.27% MAPE and 63.61% outside the 15% tolerance.
The highest quartile had 12.89% MAPE and 27.67% outside that tolerance.
All mileage values fall on an 11,000 km grid and 926 of 1,566 normalized
brand-model groups appear once. Reliable trim, actual odometer readings,
vehicle history and a larger chronological sample would help evaluate
whether tighter tolerances are feasible.

Split conformal quantile intervals covered 82.74% versus 68.34% for the
raw intervals. Mean width increased from 27.24 to 32.75 source units.
Exact interventional SHAP reconstructed both checked predictions with
zero residual. The two-record global summary is a smoke check.
The saved model is a frozen last-fold fit of the winning configuration.
No release was made. The backend passed 23 tests and the live frontend
passed seven browser workflows.

Run from the project root with the development dependencies installed.

```powershell
& .venv/Scripts/python.exe -m ml.tolerance
& .venv/Scripts/python.exe -m ml.tolerance_robust
& .venv/Scripts/python.exe -m ml.tolerance_notebook
```

Reports and the frozen bundle are in artifacts/tolerance. The separately
scaled pseudo-Huber check is stored in robust_followup.json.
For a fresh independent CSV with matching price units and schema, run
`python -m ml.evaluate_tolerance PATH_TO_FRESH_CSV`. No such CSV was
available for this run.
