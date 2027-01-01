"""Calculations behind the rainfall, comparison and dashboard pages."""
from __future__ import annotations

import pandas as pd

from src.config import HEAVY_MM, OPEN_STATUSES

HIGH_CONCERN = ["Street flooding", "River or lake overflow"]


def rainfall_summary(d: pd.DataFrame) -> dict:
    r = d["rainfall_mm"]
    wettest = d.loc[r.idxmax()] if r.notna().any() else None
    return {
        "total": float(r.sum()),
        "rainy_days": int((r >= 2.5).sum()),
        "heavy_days": int((r >= HEAVY_MM).sum()),
        "max_mm": float(r.max()) if wettest is not None else None,
        "max_date": wettest["date"] if wettest is not None else None,
        "missing": int(r.isna().sum()),
    }


def monthly_table(d: pd.DataFrame) -> pd.DataFrame:
    """Year, month, total and number of days observed."""
    g = d.groupby([d["date"].dt.year.rename("year"), d["date"].dt.month.rename("month")])["rainfall_mm"]
    return g.agg(total="sum", days="count").reset_index()


def heavy_spells(d: pd.DataFrame, threshold: float, window: int = 3) -> pd.DataFrame:
    """Periods where the rolling `window`-day total reaches `threshold`, merged when they touch."""
    s = d.groupby("date")["rainfall_mm"].first().sort_index().asfreq("D")
    roll = s.rolling(window, min_periods=window).sum()
    hits = roll[roll >= threshold]
    if hits.empty:
        return pd.DataFrame(columns=["start", "end", "days", "total_mm", "peak_day_mm"])
    run = (hits.index.to_series().diff().dt.days > window).cumsum()
    rows = []
    for _, h in hits.groupby(run.to_numpy()):
        start, end = h.index[0] - pd.Timedelta(days=window - 1), h.index[-1]
        part = s[start:end]
        rows.append({"start": start, "end": end, "days": len(part), "total_mm": part.sum(), "peak_day_mm": part.max()})
    return pd.DataFrame(rows).sort_values("total_mm", ascending=False, ignore_index=True)


def report_metrics(r: pd.DataFrame) -> dict:
    open_ = r["status"].isin(OPEN_STATUSES)
    return {
        "total": len(r),
        "open": int(open_.sum()),
        "resolved": int((r["status"] == "Resolved").sum()),
        "rejected": int((r["status"] == "Rejected").sum()),
        "high_concern": int((open_ & r["category"].isin(HIGH_CONCERN)).sum()),
    }


def monthly_reports(r: pd.DataFrame) -> pd.DataFrame:
    """Reports per month, including months with none."""
    if r.empty:
        return pd.DataFrame({"month": [], "reports": []})
    s = r.set_index("submitted_at").resample("MS").size()
    return s.rename("reports").rename_axis("month").reset_index()


def events_per_year(events: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Recorded events per city and calendar year, with zero where none were recorded."""
    e = events.drop_duplicates(["city", "event_id"])
    t = e.groupby(["city", e["start"].dt.year]).size().unstack(fill_value=0)
    return t.reindex(columns=range(first, last + 1), fill_value=0)


def area_profile(city: str, rain: pd.DataFrame, events: pd.DataFrame, cities: pd.DataFrame, first: int, last: int) -> dict:
    """Side-by-side facts for one city. Nothing here is combined into a score."""
    c = cities.set_index("city").loc[city]
    d = rain[(rain["location"] == city) & rain["date"].dt.year.between(first, last)]
    years = last - first + 1
    e = events[(events["city"] == city) & events["start"].dt.year.between(first, last)].drop_duplicates("event_id")
    return {
        "city": city,
        "state": c["state"],
        "events": len(e),
        "events_per_year": len(e) / years,
        "annual_rain_mm": d["rainfall_mm"].sum() / years,
        "heavy_days_per_year": (d["rainfall_mm"] >= HEAVY_MM).sum() / years,
        "max_day_mm": d["rainfall_mm"].max(),
        "elevation_m": c["elevation_m"],
        "slope_pct": c["slope_pct"],
        "flooded_area_pct": c["flooded_area_pct"],
        "mean_flood_duration_days": c["mean_flood_duration_days"],
        "rain_coverage": d["rainfall_mm"].notna().sum() / len(pd.date_range(f"{first}-01-01", f"{last}-12-31")),
    }


def indicators(p: dict) -> list[str]:
    """Plain-language observations from fixed rules (see docs/limitations.md)."""
    out = []
    if p["elevation_m"] <= 15:
        out.append(f"Low-lying: the city point is {p['elevation_m']:.0f} m above sea level, where drainage can be slowed by high tides or river levels.")
    if p["slope_pct"] < 0.5:
        out.append(f"Flat: about {p['slope_pct']:.1f}% slope around the city point, so water drains slowly by gravity.")
    if p["heavy_days_per_year"] >= 1:
        out.append(f"Heavy rain is regular: {p['heavy_days_per_year']:.1f} days a year reach 64.5 mm in this rainfall data.")
    if p["flooded_area_pct"] >= 1:
        out.append(f"Satellite-mapped floods have covered {p['flooded_area_pct']:.1f}% of the district.")
    return out or ["None of the fixed indicator rules apply. That does not mean the area cannot flood."]
