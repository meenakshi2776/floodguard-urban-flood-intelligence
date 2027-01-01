"""Rainfall features for the flood-event model.

Every feature for day *t* uses rainfall up to and including day *t*. City climatology
and historical event rates are fitted on training years only and stored with the model,
so nothing from a later period leaks into an earlier prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WET_DAY_MM = 2.5  # IMD definition of a rainy day
MIN_HISTORY_DAYS = 30

FEATURES = [
    "rain_1d",
    "rain_prev_1d",
    "rain_3d",
    "rain_7d",
    "rain_30d",
    "wet_spell_days",
    "rain_1d_vs_normal",
    "rain_3d_vs_normal",
    "season_sin",
    "season_cos",
    "event_rate",
]

FEATURE_LABELS = {
    "rain_1d": "Rain on the day (mm)",
    "rain_prev_1d": "Rain the day before (mm)",
    "rain_3d": "3-day rain (mm)",
    "rain_7d": "7-day rain (mm)",
    "rain_30d": "30-day rain (mm)",
    "wet_spell_days": "Consecutive wet days",
    "rain_1d_vs_normal": "Day's rain vs the city's heavy-day level",
    "rain_3d_vs_normal": "3-day rain vs the city's heavy 3-day level",
    "season_sin": "Time of year (sin)",
    "season_cos": "Time of year (cos)",
    "event_rate": "City's past event rate (per 1,000 days)",
}


def _wet_spell(rain: pd.Series) -> pd.Series:
    wet = rain >= WET_DAY_MM
    return wet.astype(int).groupby((~wet).cumsum()).cumsum()


def rolling_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add rolling rainfall features to a frame with date, location and rainfall_mm.

    Missing calendar days are inserted as unknown (not as zero), so any window that
    touches a gap is NaN and the day is reported as having insufficient data.
    """
    out = []
    for loc, g in daily.groupby("location", sort=False):
        s = g.groupby("date")["rainfall_mm"].first().sort_index().asfreq("D")
        f = pd.DataFrame(index=s.index)
        f["rain_1d"] = s
        f["rain_prev_1d"] = s.shift(1)
        for w in (3, 7, 30):
            f[f"rain_{w}d"] = s.rolling(w, min_periods=w).sum()
        f["wet_spell_days"] = _wet_spell(s).where(s.notna())
        doy = 2 * np.pi * f.index.dayofyear / 365.25
        f["season_sin"], f["season_cos"] = np.sin(doy), np.cos(doy)
        f.insert(0, "location", loc)
        out.append(f.rename_axis("date").reset_index())
    return pd.concat(out, ignore_index=True)


def fit_climatology(features: pd.DataFrame, labels: pd.Series | None = None) -> pd.DataFrame:
    """Per-city 99th percentile of 1-day and 3-day rain, and the recorded event rate."""
    g = features.groupby("location")
    clim = pd.DataFrame({"p99_1d": g["rain_1d"].quantile(0.99), "p99_3d": g["rain_3d"].quantile(0.99)})
    if labels is not None:
        clim["event_rate"] = 1000 * labels.groupby(features["location"]).mean()
    return clim


def add_relative_features(features: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    """Join training-period climatology and scale rain by what is unusual for the city."""
    f = features.join(clim, on="location")
    f["rain_1d_vs_normal"] = f["rain_1d"] / f["p99_1d"]
    f["rain_3d_vs_normal"] = f["rain_3d"] / f["p99_3d"]
    return f


def label_days(days: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """1 if a day-precise event covers the day, NaN if only a vague one does, else 0."""
    y = pd.Series(0.0, index=days.index)
    for precise, value in ((False, np.nan), (True, 1.0)):
        for e in events[events["day_precise"] == precise].itertuples():
            hit = (days["location"] == e.city) & days["date"].between(e.start, e.end)
            y[hit] = value
    return y
