"""Monthly rainfall forecasting with rolling-origin evaluation."""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd

from src.config import MODEL_DIR

METRICS_FILE = MODEL_DIR / "forecast_metrics.json"
MIN_YEARS = 6  # complete years needed before a forecast is offered


class NotEnoughHistory(ValueError):
    """The series is too short or too patchy to forecast responsibly."""


def monthly_totals(daily: pd.DataFrame, max_missing: int = 3) -> pd.Series:
    """Monthly rainfall totals in mm. Months missing more than `max_missing` days are NaN."""
    s = daily.groupby("date")["rainfall_mm"].first().sort_index()
    if s.empty:
        return pd.Series(dtype=float)
    total, valid = s.resample("MS").sum(), s.resample("MS").count()
    return total.where(valid >= total.index.days_in_month - max_missing).rename("rainfall_mm")


def _index(y: pd.Series, h: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")


def seasonal_naive(y: pd.Series, h: int) -> np.ndarray:
    return np.resize(y.iloc[-12:].to_numpy(), h)


def climatology(y: pd.Series, h: int) -> np.ndarray:
    mean = y.groupby(y.index.month).mean()
    return mean.loc[_index(y, h).month].to_numpy()


def moving_average(y: pd.Series, h: int, years: int = 5) -> np.ndarray:
    return climatology(y.iloc[-12 * years :], h)


def exponential_smoothing(y: pd.Series, h: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            y.to_numpy(), seasonal="add", seasonal_periods=12, initialization_method="estimated"
        ).fit()
    return np.clip(fit.forecast(h), 0, None)


def sarima(y: pd.Series, h: int) -> np.ndarray:
    """Seasonal ARIMA (1,0,0)(0,1,1)12 on square-root rainfall, which tames the skew."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(np.sqrt(y.to_numpy()), order=(1, 0, 0), seasonal_order=(0, 1, 1, 12)).fit(disp=False, maxiter=60)
    return np.clip(fit.forecast(h), 0, None) ** 2


def _lag_row(values: list[float], month: int) -> list[float]:
    past = values[-12::-12][:5]
    return [
        np.sin(2 * np.pi * month / 12),
        np.cos(2 * np.pi * month / 12),
        values[-12],
        float(np.mean(past)),
        values[-1],
        float(np.mean(values[-3:])),
    ]


def random_forest(y: pd.Series, h: int) -> np.ndarray:
    """Random-forest regression on calendar, seasonal-lag and recent-rain features."""
    from sklearn.ensemble import RandomForestRegressor

    v, months = y.tolist(), y.index.month
    x = [_lag_row(v[:i], months[i]) for i in range(24, len(v))]
    model = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42).fit(x, v[24:])
    for m in _index(y, h).month:  # recursive: each forecast becomes the next step's lag
        v.append(float(model.predict([_lag_row(v, m)])[0]))
    return np.array(v[-h:])


METHODS: dict[str, Callable[[pd.Series, int], np.ndarray]] = {
    "Seasonal naive": seasonal_naive,
    "Monthly average (all years)": climatology,
    "Moving average (last 5 years)": moving_average,
    "Exponential smoothing": exponential_smoothing,
    "Seasonal ARIMA": sarima,
    "Random forest": random_forest,
}
# Fast enough to compare live on a user's own series.
QUICK_METHODS = ["Seasonal naive", "Monthly average (all years)", "Moving average (last 5 years)", "Exponential smoothing"]


def regression_scores(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = np.asarray(actual) - np.asarray(pred)
    ss = float(((actual - np.mean(actual)) ** 2).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "r2": 1 - float((err**2).sum()) / ss if ss > 0 else None,
    }


def backtest(y: pd.Series, method: str, first_year: int, last_year: int) -> pd.DataFrame:
    """Forecast each calendar year from data that ended the December before."""
    rows = []
    for year in range(first_year, last_year + 1):
        train, test = y[y.index.year < year], y[y.index.year == year]
        if len(test):
            pred = METHODS[method](train, len(test))
            rows.append(pd.DataFrame({"month": test.index, "actual": test.to_numpy(), "forecast": pred}))
    return pd.concat(rows, ignore_index=True)


def error_band(bt: pd.DataFrame, months: pd.DatetimeIndex, level: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Empirical error quantiles from the backtest, pooling each month with its neighbours."""
    err = (bt["actual"] - bt["forecast"]).to_numpy()
    m = bt["month"].dt.month.to_numpy()
    lo, hi = [], []
    for k in months.month:
        gap = np.abs(m - k)
        near = err[np.minimum(gap, 12 - gap) <= 1]
        lo.append(np.quantile(near, (1 - level) / 2))
        hi.append(np.quantile(near, (1 + level) / 2))
    return np.array(lo), np.array(hi)


@dataclass
class Forecast:
    method: str
    history: pd.Series
    table: pd.DataFrame  # month, forecast, low, high
    scores: dict
    backtest: pd.DataFrame


def usable_series(y: pd.Series) -> pd.Series:
    """Longest gap-free run ending at the latest complete month, or raise."""
    y = y.copy()
    while len(y) and np.isnan(y.iloc[-1]):
        y = y.iloc[:-1]
    gaps = y[y.isna()]
    if len(gaps):
        y = y[y.index > gaps.index[-1]]
    if len(y) < 12 * MIN_YEARS:
        raise NotEnoughHistory(
            f"A forecast needs at least {MIN_YEARS} years of monthly totals without gaps; "
            f"this series has {len(y) / 12:.1f}."
        )
    return y


def make_forecast(monthly: pd.Series, horizon: int = 12, method: str | None = None) -> Forecast:
    """Forecast `horizon` months. Without a method, the best quick one is chosen by backtest."""
    y = usable_series(monthly)
    last = y.index[-1].year if y.index[-1].month == 12 else y.index[-1].year - 1
    first = max(y.index[0].year + 4, last - 9)
    if method is None:
        tests = {m: backtest(y, m, first, last) for m in QUICK_METHODS}
        method = min(tests, key=lambda m: (tests[m]["actual"] - tests[m]["forecast"]).abs().mean())
        bt = tests[method]
    else:
        bt = backtest(y, method, first, last)
    months = _index(y, horizon)
    pred = METHODS[method](y, horizon)
    lo, hi = error_band(bt, months)
    table = pd.DataFrame(
        {"month": months, "forecast": pred, "low": np.clip(pred + lo, 0, None), "high": np.clip(pred + hi, 0, None)}
    )
    return Forecast(method, y, table, regression_scores(bt["actual"], bt["forecast"]), bt)


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    return json.loads(METRICS_FILE.read_text())
