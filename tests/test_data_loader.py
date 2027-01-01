import pandas as pd

from src.config import CITIES, INCIDENT_CATEGORIES, REPORT_STATUSES
from src.data_loader import load_cities, load_events, load_rainfall, load_sample_reports


def test_rainfall_is_complete_and_unique():
    d = load_rainfall()
    assert set(d["location"]) == set(CITIES)
    assert not d.duplicated(["location", "date"]).any()
    assert d["rainfall_mm"].between(0, 1825).all()
    for _, g in d.groupby("location"):
        assert len(g) == (g["date"].max() - g["date"].min()).days + 1


def test_known_archive_values():
    """Values read directly from the Open-Meteo archive API for 19.08, 72.88."""
    d = load_rainfall().query("location == 'Mumbai'").set_index("date")["rainfall_mm"]
    assert d["2019-07-01":"2019-07-05"].tolist() == [36.6, 26.3, 15.2, 21.5, 15.9]


def test_events_have_valid_ranges_and_repaired_dates():
    e = load_events()
    assert (e["end"] >= e["start"]).all()
    assert e.loc[e["day_precise"], "days"].max() <= 10
    # Written "07/03/18" in the source, which means 3 July 2018 and not 7 March.
    assert ((e["city"] == "Mumbai") & (e["start"] == "2018-07-03") & e["date_repaired"]).any()
    # 2021 is day-first in the source and must stay untouched.
    assert not e.loc[e["start"].dt.year == 2021, "date_repaired"].any()


def test_repaired_events_fall_on_wetter_days():
    d, e = load_rainfall(), load_events()
    d["rank"] = d.groupby("location")["rainfall_mm"].rank(pct=True)
    rank = d.set_index(["location", "date"])["rank"]
    e = e[e["date_repaired"] & e["day_precise"]]
    assert pd.Series([rank.get((r.city, r.start)) for r in e.itertuples()]).mean() > 0.8


def test_cities_and_sample_reports():
    assert load_cities()["city"].tolist() == list(CITIES)
    s = load_sample_reports()
    assert s["is_demo"].all() and s["report_id"].str.startswith("DEMO-").all()
    assert set(s["category"]) <= set(INCIDENT_CATEGORIES) and set(s["status"]) <= set(REPORT_STATUSES)
    assert "latitude" not in s
