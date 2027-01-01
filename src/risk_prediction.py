"""Load the trained flood-event model, score days and explain the scores.

The model estimates the probability that the IMD-based flood inventory would record a
flood or damaging heavy-rain event in a city's district on a given day. The Low /
Moderate / High category is a band on that probability; the cut-offs were chosen on
out-of-fold training predictions (see docs/model_card.md).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_DIR, NO_DATA, RISK_LEVELS
from src.feature_engineering import FEATURES, MIN_HISTORY_DAYS, add_relative_features, rolling_features

MODEL_FILE = MODEL_DIR / "risk_model.joblib"
METRICS_FILE = MODEL_DIR / "risk_metrics.json"


class ModelUnavailable(RuntimeError):
    """Raised when the model file is missing or cannot be read."""


@dataclass
class RiskModel:
    estimator: object
    climatology: pd.DataFrame  # per-city p99_1d, p99_3d, event_rate (training years)
    typical: pd.DataFrame  # per-city, per-month median features, used for explanations
    moderate: float
    high: float
    name: str

    @property
    def cities(self) -> list[str]:
        return sorted(self.climatology.index)

    def probability(self, x: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(x[FEATURES])[:, 1]

    def band(self, p: float) -> str:
        if np.isnan(p):
            return NO_DATA
        return RISK_LEVELS[int(p >= self.moderate) + int(p >= self.high)]


@lru_cache(maxsize=1)
def load_model() -> RiskModel:
    try:
        return RiskModel(**joblib.load(MODEL_FILE))
    except Exception as exc:  # missing file, version mismatch, corrupt download
        raise ModelUnavailable(
            f"The risk model could not be loaded from {MODEL_FILE.name}. "
            "Run `python -m training.train_risk_model` to rebuild it."
        ) from exc


@lru_cache(maxsize=1)
def load_metrics() -> dict:
    return json.loads(METRICS_FILE.read_text())


def score_days(daily: pd.DataFrame, model: RiskModel | None = None) -> pd.DataFrame:
    """Score every day in `daily` (date, location, rainfall_mm).

    Days without 30 days of complete history, and cities the model was not trained on,
    get a NaN probability and the "Insufficient Data" category.
    """
    model = model or load_model()
    x = add_relative_features(rolling_features(daily), model.climatology)
    ok = x[FEATURES].notna().all(axis=1)
    x["probability"] = np.nan
    if ok.any():
        x.loc[ok, "probability"] = model.probability(x[ok])
    x["risk"] = [model.band(p) for p in x["probability"]]
    return x


def score_latest(daily: pd.DataFrame, when: pd.Timestamp, location: str, model: RiskModel | None = None) -> pd.Series:
    """Score one day for one location using only the rainfall needed for it."""
    model = model or load_model()
    when = pd.Timestamp(when)
    start = when - pd.Timedelta(days=MIN_HISTORY_DAYS + 30)
    d = daily[(daily["location"] == location) & daily["date"].between(start, when)]
    if d.empty:
        return pd.Series({"location": location, "date": when, "probability": np.nan, "risk": NO_DATA})
    scored = score_days(d, model)
    row = scored[scored["date"] == when]
    if row.empty:
        return pd.Series({"location": location, "date": when, "probability": np.nan, "risk": NO_DATA})
    return row.iloc[0]


# Related inputs are swapped together, otherwise "3-day rain" could be lower than "1-day rain".
FACTOR_GROUPS = {
    "Rain on the day": ["rain_1d", "rain_1d_vs_normal"],
    "Past 3 days": ["rain_prev_1d", "rain_3d", "rain_3d_vs_normal"],
    "Past week and month": ["rain_7d", "rain_30d", "wet_spell_days"],
    "Time of year": ["season_sin", "season_cos"],
    "City's past record": ["event_rate"],
}


def _logit(p: np.ndarray | float) -> np.ndarray | float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def explain(row: pd.Series, model: RiskModel | None = None) -> pd.DataFrame:
    """How much each group of inputs moved this score away from a typical day.

    Each group is replaced, one at a time, by what is typical for the city in that month
    (or by the all-city average for season and event record). `effect` is the resulting
    change in log-odds: positive means the actual value raised the estimate. Effects are
    model sensitivities, not physical causes, and need not add up to the total.
    """
    model = model or load_model()
    base = pd.DataFrame([row[FEATURES].astype(float)])
    p0 = float(model.probability(base)[0])
    typical = model.typical.loc[(row["location"], pd.Timestamp(row["date"]).month)]
    overall = model.typical.groupby(level=0).mean().mean()
    rows = []
    for name, cols in FACTOR_GROUPS.items():
        ref = overall if name in ("Time of year", "City's past record") else typical
        alt = base.copy()
        for c in cols:
            alt[c] = float(ref[c])
        p1 = float(model.probability(alt)[0])
        rows.append({"factor": name, "effect": _logit(p0) - _logit(p1), "without": p1})
    return pd.DataFrame(rows).sort_values("effect", key=np.abs, ascending=False, ignore_index=True)


def intensity_class(mm: float) -> str:
    """IMD daily rainfall intensity class. This is a rule, not a model output."""
    if mm is None or np.isnan(mm):
        return NO_DATA
    for limit, name in (
        (204.5, "Extremely heavy"),
        (115.6, "Very heavy"),
        (64.5, "Heavy"),
        (15.6, "Moderate"),
        (2.5, "Light"),
        (0.1, "Very light"),
    ):
        if mm >= limit:
            return name
    return "No rain"
