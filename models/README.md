# Models

| File | Written by |
|---|---|
| `risk_model.joblib` | `python -m training.train_risk_model` |
| `risk_metrics.json` | the same run: validation, test, per-category and per-city results |
| `forecast_metrics.json` | `python -m training.train_forecasting_model`: chosen method and errors per city |

`risk_model.joblib` is a pickle, so load it only from a source you trust, with the library versions pinned in `requirements.txt`. Results and limits are in [docs/model_card.md](../docs/model_card.md).
