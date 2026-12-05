# Viva questions

**Why regression and why this dataset?** The label is a continuous advertised
price. The CSV contains historical listings across Sri Lankan towns.

**Why compare against Linear Regression?** The baseline measures what is
possible with simple additive effects. Ensembles can learn interactions
such as a manufacture year's different effect across brands.

**What distinguishes Random Forest from CatBoost?** Random Forest averages
independent trees trained on resampled data. CatBoost adds trees sequentially
and incorporates categorical features directly.

**How were tuning and leakage controlled?** Optuna minimizes MAE across
forward validation folds. Encoding is fitted per fold without its validation
rows. A relisting signature purges suspected repeats at each split boundary.
Selection is complete before test metrics are computed.

**Why MAE?** MAE summarizes typical absolute error in the same unit as the
target. RMSE is more responsive to large errors. R² measures improvement
against the test mean benchmark, and MAPE reports relative error.

**How do you check overfitting?** Compare final training MAE to the
forward-validation MAE, then inspect held-out residuals and errors by year,
brand and price range.

**What does an 80% interval mean?** Two conditional quantiles define the
range. The experiment compares the share of later listings inside that
range against the nominal 80% and reports average width.

**How does SHAP work?** It divides the difference between a baseline and
the prediction into feature contributions. Local results explain one
prediction. Mean absolute contributions summarize a sample globally.

**Can the API estimate future prices?** It estimates historical asking
prices for a supplied specification. Policy changes and inflation may
limit transportability. They are absent from training.

**What happens with an unseen model?** The API returns 422 for unsupported
brand-model pairs. Observed but rare specifications produce a warning.

**How is the service run?** FastAPI loads serialized artifacts once at
startup. Health reports readiness. Consult the model card for actual
scores and the deployment guide for the provisioning steps.

