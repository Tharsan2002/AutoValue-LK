# Exploratory analysis

Run `python -m ml.report --eda`. Figures are saved locally under
`results/figures`.

| Figure | Interpretation |
| --- | --- |
| Price distribution | The median is 43 source units and the 95th percentile is 125. MAE keeps the primary score interpretable despite the right tail. |
| Upper price tail | The maximum is 790. Investigate errors in the high-price quartile and keep valid expensive rows. |
| Brand and model distributions | Toyota, Suzuki and Nissan dominate the sample. Rare and unseen categories deserve separate treatment. |
| Prices by brand and model | Inspect group medians and spread together, since year and specifications vary within each group. |
| Year versus price | The scatter shows broad dispersion at each age. Year alone cannot capture differences among models. |
| Mileage versus price | The observed 11,000-km spacing limits precision and produces repeated specification combinations. |
| Engine versus price | The scatter retains unusual engine and price combinations so the analyst can inspect them. |
| Prices by fuel and transmission | Compare group spread and representation before interpreting category effects. |
| Prices by condition | The NEW label appears with substantial mileage. Physical condition is excluded from model inputs. |
| Numeric correlations | Pairwise linear associations help screen relationships that trees can model nonlinearly. |
| Raw missing values | The raw CSV has no null cells. Invalid and unparseable values are still checked separately. |

