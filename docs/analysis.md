# Model performance: LightGBM, binary target

LightGBM predicts the sign of the 15-minute spread correctly 55.3% of the time, better than a coin flip (50.1%) but well below simply repeating the previous quarter-hour's sign (75.3%). Its trading signals still earned 494,898 over the 2023 test year, almost two thirds of it from short trades.

Run `runs/2026-11-09_21-48-40`: `config.yaml` as in the repository (LightGBM, binary target, wind/solar/load plus calendar features, no lagged spread), 365 daily walk-forward folds of 96 quarter-hours, retrained every fold. XGBoost has not been rerun yet; see [Next steps](#next-steps).

## Classification

| Metric | LightGBM | Always the most common label | Same label as the previous step |
| --- | --- | --- | --- |
| Accuracy | 0.553 | 0.501 | **0.753** |
| Precision | 0.560 | | |
| Recall | 0.506 | | |
| F1 | 0.531 | | |
| Log loss | 0.689 | | |
| AUC | 0.577 | | |

The spread's sign is very persistent: three quarter-hours out of four keep the previous sign. The model does not see the previous spread (`lag_columns` is empty), so it cannot use that. Whether it may depends on when a prediction is made: if the previous quarter-hour's spread is known at that moment, adding `spread` to `lag_columns` is the obvious next step; if trading is day-ahead, the persistence baseline is not available in practice either.

![ROC curve](images/lightgbm_roc.png)

## Trading

Go long when P(up) > 0.55, short when P(down) > 0.55; PnL = signal × spread.

| Metric | Total | Long | Short |
| --- | --- | --- | --- |
| Trades | 20,865 | 9,032 | 11,833 |
| PnL | 494,898 | 176,072 | 318,826 |
| PnL per trade | 23.72 | 19.49 | 26.94 |
| Win rate | 57% | 57% | 58% |

Sharpe ratio on daily PnL: 6.54 (annualised with 365 days). Maximum drawdown: 19,881. Earlier versions of this page reported a Sharpe ratio of about 1.5; that figure treated every 15-minute row as a day and is not comparable.

![Cumulative PnL](images/lightgbm_cumulative_pnl.png)

Short PnL grows fastest from February to May and flattens after October; long PnL has one large jump at the end of June.

### By month

Q2 is the strongest quarter (211,386) and Q4 the weakest (34,451); short trades lose money in August, November and December.

| Month | Long | Short | Total |
| --- | --- | --- | --- |
| Jan | 14,733 | 41,166 | 55,898 |
| Feb | -140 | 50,548 | 50,407 |
| Mar | 13,386 | 32,400 | 45,786 |
| Apr | 20,717 | 94,806 | 115,523 |
| May | 6,860 | 30,527 | 37,387 |
| Jun | 53,207 | 5,269 | 58,476 |
| Jul | 8,505 | 38,153 | 46,658 |
| Aug | 15,543 | -4,005 | 11,539 |
| Sep | 3,355 | 35,419 | 38,774 |
| Oct | 10,795 | 7,479 | 18,274 |
| Nov | 16,172 | -2,933 | 13,239 |
| Dec | 12,940 | -10,002 | 2,938 |

### By hour of day (UTC)

Hours 7–12 earn 305,524, 62% of the total; 16:00 is the only losing hour.

| Hour | Long | Short | Total |
| --- | --- | --- | --- |
| 0 | 7,794 | 1,329 | 9,123 |
| 1 | 3,569 | 1,837 | 5,406 |
| 2 | 3,719 | -2,218 | 1,501 |
| 3 | 4,059 | 4,641 | 8,700 |
| 4 | 2,641 | 493 | 3,133 |
| 5 | 6,144 | 5,757 | 11,900 |
| 6 | -159 | 4,244 | 4,085 |
| 7 | 18,677 | 10,194 | 28,871 |
| 8 | 20,073 | 31,452 | 51,525 |
| 9 | 10,435 | 38,099 | 48,533 |
| 10 | 10,949 | 61,813 | 72,762 |
| 11 | 7,118 | 51,109 | 58,227 |
| 12 | 17,550 | 28,056 | 45,606 |
| 13 | 6,801 | 20,681 | 27,483 |
| 14 | 7,131 | 21,334 | 28,466 |
| 15 | 2,390 | 6,533 | 8,923 |
| 16 | -5,070 | 2,229 | -2,842 |
| 17 | 4,187 | -205 | 3,982 |
| 18 | 11,550 | 2,906 | 14,456 |
| 19 | 24,532 | 13,495 | 38,027 |
| 20 | 5,587 | 5,339 | 10,926 |
| 21 | 2,650 | -350 | 2,301 |
| 22 | 3,925 | 5,438 | 9,364 |
| 23 | -178 | 4,620 | 4,442 |

### By day of week

Weekends earn 140,573 (28%) from 2 of 7 days; Tuesday and Sunday are the best days.

| Day | Long | Short | Total |
| --- | --- | --- | --- |
| Monday | 47,763 | 23,529 | 71,293 |
| Tuesday | 10,474 | 92,354 | 102,828 |
| Wednesday | 18,264 | 41,154 | 59,418 |
| Thursday | 31,023 | 52,211 | 83,235 |
| Friday | 14,592 | 22,960 | 37,552 |
| Saturday | 11,658 | 30,188 | 41,845 |
| Sunday | 42,297 | 56,430 | 98,728 |

## Features

![Feature importances](images/lightgbm_feature_importances.png)

The model splits most on `day_of_year`, ahead of wind, load and solar. With one test year, a feature that marks the position in the year can fit that year's pattern rather than a lasting effect; dropping it is worth testing.

## Next steps

- Decide whether the previous spread is known at prediction time. If yes, add `spread` to `lag_columns` and compare with the 0.753 persistence baseline.
- Rerun with `model: {name: xgboost}` and add its column to the tables above.
- Test without `day_of_year` and `day_of_month`.
