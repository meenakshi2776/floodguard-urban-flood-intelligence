import pandas as pd
import pytest

from src import analytics as an
from src.data_loader import load_cities, load_events, load_rainfall


def frame(values, start="2024-06-01"):
    return pd.DataFrame({"date": pd.date_range(start, periods=len(values)), "rainfall_mm": values})


def test_summary():
    s = an.rainfall_summary(frame([0, 2.5, 64.5, None, 100]))
    assert s["total"] == 167 and s["rainy_days"] == 3 and s["heavy_days"] == 2 and s["missing"] == 1
    assert s["max_date"] == pd.Timestamp("2024-06-05")


def test_heavy_spells():
    s = an.heavy_spells(frame([0, 0, 50, 60, 50, 0, 0, 0, 0, 0, 0, 0, 40, 70, 0]), 100)
    assert s["total_mm"].tolist() == [160, 110] and s["peak_day_mm"].tolist() == [60, 70]
    assert an.heavy_spells(frame([1, 1, 1]), 100).empty


def test_report_metrics_and_months():
    r = pd.DataFrame({"status": ["Submitted", "Resolved", "Rejected", "Verified"], "category": ["Street flooding", "Street flooding", "Blocked drainage", "Blocked drainage"],
                      "submitted_at": pd.to_datetime(["2025-01-05", "2025-01-20", "2025-03-01", "2025-03-02"])})
    assert an.report_metrics(r) == {"total": 4, "open": 2, "resolved": 1, "rejected": 1, "high_concern": 1}
    assert an.monthly_reports(r)["reports"].tolist() == [2, 0, 2]
    assert an.monthly_reports(r.iloc[:0]).empty


def test_area_profile_against_raw_data():
    rain, ev = load_rainfall(), load_events()
    p = an.area_profile("Mumbai", rain, ev, load_cities(), 2010, 2023)
    raw = rain[(rain.location == "Mumbai") & rain.date.dt.year.between(2010, 2023)].rainfall_mm.sum() / 14
    assert p["annual_rain_mm"] == pytest.approx(raw) and p["rain_coverage"] == 1
    assert p["events"] == an.events_per_year(ev, 2010, 2023).loc["Mumbai"].sum()
