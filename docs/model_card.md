# AutoValue LK model card

Selected estimator: **xgboost**. Its forward-validation MAE was 6.181, the lowest among the evaluated configurations.

Target scale: `source_price_units`. Train/test boundary: 2025-02-02. Training records: 7,747. Holdout records: 1,963. Purged likely relistings: 60.

| Model | Default CV MAE | Tuned CV MAE | Test MAE | Test RMSE | Test R² | Test MAPE | Fit s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| linear | 9.915 | — | 9.097 | 20.639 | 0.767 | 26.81% | 0.09 |
| random_forest | 6.355 | 6.851 | 4.913 | 13.854 | 0.895 | 12.46% | 6.22 |
| xgboost | 6.585 | 6.181 | 5.240 | 14.138 | 0.891 | 13.42% | 0.28 |
| catboost | 6.990 | 6.945 | 6.207 | 14.514 | 0.885 | 16.24% | 27.14 |

Random Forest had lower holdout MAE (4.913 versus 5.240). XGBoost remained
selected because its validation MAE was lower and the decision was locked before
scoring the holdout. XGBoost's holdout MAE was 4.253 for the 1,715 listings with
seen brand-model pairs and 12.065 for the 248 listings with unseen pairs.

## Selected settings

```json
{
  "n_estimators": 240,
  "max_depth": 8,
  "learning_rate": 0.11455034672382162,
  "subsample": 0.8595304694689628,
  "colsample_bytree": 0.6202083881990965,
  "reg_alpha": 0.0004993515273965266,
  "reg_lambda": 0.25700426283788297
}
```

Training MAE was 3.417 and validation MAE was 6.181. The difference includes both fitting optimism and changes in listing composition over time.

## Prediction intervals

CatBoost 0.10 and 0.90 quantile models covered 74.99% of later listings. Average interval width was 18.943. There were 6 quantile crossings before ordering. Lower and upper pinball losses were 1.588 and 1.805.

Range classification is disabled under the 75% minimum-coverage rule. The interval is an estimate for historical listing prices.

## SHAP

Global importance uses 300 sampled development records. Maximum observed additivity error was 7.62939e-05. The most influential inputs by mean absolute attribution were manufacturing_year, transmission, brand.

## Limitations

The data cover a short historical window. Mileage is discretized, model categories are sparse, and asking prices can differ from negotiated sale prices. The experiment cannot establish causal effects or forecast future prices. See the [data card](../data/DATA_CARD.md).
