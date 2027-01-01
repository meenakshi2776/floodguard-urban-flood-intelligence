"""Generate data/sample_reports.csv: invented reports for demonstrating the dashboard.

They are random combinations of category, city, status and date. They have no
coordinates or descriptions, and the app always labels them as demonstration data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CITIES, DATA_DIR, INCIDENT_CATEGORIES, REPORT_STATUSES


def main(n: int = 120) -> None:
    rng = np.random.default_rng(7)
    months = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
    weight = np.array([1, 1, 1, 2, 3, 9, 14, 13, 10, 7, 4, 1], float)
    month = rng.choice(len(months), n, p=weight / weight.sum())
    when = months[month] + pd.to_timedelta(rng.integers(0, 28 * 24 * 60, n), unit="min")
    df = pd.DataFrame(
        {
            "report_id": [f"DEMO-{i:04d}" for i in range(1, n + 1)],
            "category": rng.choice(INCIDENT_CATEGORIES, n, p=[0.34, 0.2, 0.16, 0.18, 0.05, 0.07]),
            "city": rng.choice(list(CITIES), n),
            "status": rng.choice(REPORT_STATUSES, n, p=[0.24, 0.18, 0.16, 0.34, 0.08]),
            "submitted_at": when,
            "is_demo": True,
        }
    ).sort_values("submitted_at")
    df.to_csv(DATA_DIR / "sample_reports.csv", index=False, date_format="%Y-%m-%d %H:%M")


if __name__ == "__main__":
    main()
