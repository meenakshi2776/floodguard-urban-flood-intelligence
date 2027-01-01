"""Choose and evaluate a monthly rainfall forecasting method for each city.

    python -m training.train_forecasting_model

Methods are compared on 2016-2019 (one-year-ahead, rolling origin). The winner is then
scored on 2020-2025, which played no part in the choice. Methods are refitted in the app
because they fit in well under a second; this script only stores the choice and scores.
"""
from __future__ import annotations

import json

import pandas as pd

from src.data_loader import load_rainfall
from src.forecasting import METHODS, METRICS_FILE, backtest, error_band, monthly_totals, regression_scores

SELECT, REPORT = (2016, 2019), (2020, 2025)


def main() -> None:
    rain, cities, pooled = load_rainfall(), {}, {m: [] for m in METHODS}
    for city, d in rain.groupby("location"):
        y = monthly_totals(d)
        val, test = {}, {}
        for m in METHODS:
            val[m] = backtest(y, m, *SELECT)
            test[m] = backtest(y, m, *REPORT)
            pooled[m].append(test[m])
        best = min(METHODS, key=lambda m: (val[m]["actual"] - val[m]["forecast"]).abs().mean())
        lo, hi = error_band(val[best], pd.DatetimeIndex(test[best]["month"]))
        inside = test[best]["actual"].between((test[best]["forecast"] + lo).clip(lower=0), test[best]["forecast"] + hi)
        r = lambda d: {k: round(v, 3) for k, v in d.items()}  # noqa: E731
        cities[city] = {
            "method": best,
            "validation_mae": {m: round((v["actual"] - v["forecast"]).abs().mean(), 2) for m, v in val.items()},
            "test": r(regression_scores(test[best]["actual"], test[best]["forecast"])),
            "test_all_methods": {m: r(regression_scores(t["actual"], t["forecast"])) for m, t in test.items()},
            "interval_coverage": round(float(inside.mean()), 3),
        }
        print(city, best, cities[city]["test"], "coverage", cities[city]["interval_coverage"])
    overall = {}
    for m, parts in pooled.items():
        t = pd.concat(parts)
        overall[m] = {k: round(v, 3) for k, v in regression_scores(t["actual"], t["forecast"]).items()}
    print(pd.DataFrame(overall).T)
    METRICS_FILE.write_text(json.dumps(
        {"target": "monthly rainfall total (mm)", "horizon_months": 12,
         "selection_years": list(SELECT), "test_years": list(REPORT),
         "interval": "80% empirical error quantiles", "overall_test": overall, "cities": cities}, indent=2) + "\n")


if __name__ == "__main__":
    main()
