"""Read the bundled datasets."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from src.config import DATA_DIR

EVENT_RECORD_END = pd.Timestamp("2023-12-31")  # the flood inventory stops here


@lru_cache(maxsize=1)
def _rainfall() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "rainfall_daily.csv.gz", parse_dates=["date"])


@lru_cache(maxsize=1)
def _events() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "flood_events.csv", parse_dates=["start", "end"], keep_default_na=False)


@lru_cache(maxsize=1)
def _cities() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "cities.csv")


def load_rainfall() -> pd.DataFrame:
    """Daily rainfall (mm) for the covered cities, from the Open-Meteo archive."""
    return _rainfall().copy()


def load_events() -> pd.DataFrame:
    """Recorded flood events that name a covered city's district (India Flood Inventory)."""
    return _events().copy()


def load_cities() -> pd.DataFrame:
    """Environmental indicators, one row per city."""
    return _cities().copy()


def load_sample_reports() -> pd.DataFrame:
    """Invented reports for demonstrating the dashboard. Never mixed with real ones."""
    return pd.read_csv(DATA_DIR / "sample_reports.csv", parse_dates=["submitted_at"])
