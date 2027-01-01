# Model card: flood-event risk model

| | |
|---|---|
| Model | XGBoost classifier, 200 trees of depth 4, with monotone constraints |
| Files | `models/risk_model.joblib`, `models/risk_metrics.json` |
| Author | Meenakshi Singanamala |
| Reproduce | `python -m training.train_risk_model` |

## What it predicts

The probability that the India Flood Inventory **records** a flood or damaging heavy-rain event in a city's district on a given day, from rain up to that day.

That is not the same as "a flood will happen here". Small floods often go unrecorded, and the label covers a whole district.

## Inputs

Rain on the day and the day before; 3-, 7- and 30-day totals; consecutive wet days; the day's and 3-day rain divided by the city's own 99th percentile; time of year (sine and cosine); and the city's past event rate. The percentiles and event rates come from training years only.

## Data and validation

| Period | Use | City-days | Event days |
|---|---|---|---|
| 2000–2019 | Training, with model choice by expanding-window validation on 2012–2014, 2015–2017 and 2018–2019 | 64,666 | 627 |
| 2020–2023 | Final test | 13,970 | 134 |

Each validation block is predicted by models trained only on earlier years. Days covered only by a vague entry (longer than ten days) are excluded everywhere.

### Model comparison (validation)

| Model | Average precision | ROC-AUC |
|---|---|---|
| XGBoost | 0.083 | 0.906 |
| Gradient Boosting | 0.082 | 0.901 |
| XGBoost (monotone) | 0.080 | 0.906 |
| Random Forest | 0.080 | 0.905 |
| Gradient Boosting (monotone) | 0.078 | 0.895 |
| Decision Tree | 0.063 | 0.858 |
| Logistic Regression | 0.059 | 0.904 |
| Baseline: rain amount | 0.052 | 0.884 |
| Baseline: city and month | 0.022 | 0.764 |

Average precision is the main measure because only about 1% of days are event days.

**Choice.** Differences under 0.005 in average precision are treated as a tie, and ties go to a monotone model, in which more rain can never lower the estimate. XGBoost (monotone) was within that margin of the best.

**Disclosure.** The unconstrained XGBoost was scored on the test years first (ROC-AUC 0.885, average precision 0.076). The monotone version was then adopted for its behaviour, using validation scores, although it does slightly worse on the test. So the test years were looked at twice, and no tuning was done on them.

## Results on 2020–2023

| Measure | Value |
|---|---|
| ROC-AUC | 0.881 (95% interval 0.851 to 0.909) |
| Average precision | 0.068 (95% interval 0.044 to 0.114); base rate 0.010 |
| Brier score | 0.0097; always predicting the base rate gives 0.0095 |

| At category | Accuracy | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|
| Moderate or High | 0.818 | 0.040 | 0.776 | 0.075 | 104 | 2517 | 30 | 11319 |
| High only | 0.977 | 0.083 | 0.142 | 0.105 | 19 | 209 | 115 | 13627 |

| Category | City-days | Event days | Observed rate | Mean model score |
|---|---|---|---|---|
| Low Risk | 11,349 | 30 | 0.3% | 0.2% |
| Moderate Risk | 2,393 | 85 | 3.5% | 3.7% |
| High Risk | 228 | 19 | 8.3% | 25.4% |

Category cut-offs were set on validation predictions: Moderate starts where 80% of event days are caught, High where F1 is best.

### How to read this

- **It ranks days well, but barely better than rain alone.** Ordering days by rainfall relative to the city's normal gives ROC-AUC 0.873 and average precision 0.075. The model's advantage in ROC-AUC is small, its average precision is slightly lower, and the intervals overlap.
- **Most flagged days are false alarms.** Precision at Moderate or above is 4%.
- **Accuracy is misleading.** Always predicting "no event" would score about 99%.
- **High scores are overconfident.** High Risk days scored 25% on average and 8% had an event. The app therefore leads with the category and its observed rate.
- **It differs by city.** Mumbai and Ahmedabad do well. Bengaluru (ROC-AUC 0.78) and Kolkata (one test event) do not. Full figures are in `risk_metrics.json`.

## Explanations

For each estimate, groups of inputs are replaced one at a time with what is typical for that city and month, and the change in log-odds is shown. This is a sensitivity analysis. It does not show physical causes, and the effects need not add up.

## Intended use

Education, exploration and research. **Not** for warnings, evacuation, insurance, property or engineering decisions.
