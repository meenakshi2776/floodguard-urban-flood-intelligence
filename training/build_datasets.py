"""Build the files in data/ from the raw sources.

Usage
-----
    python -m training.build_datasets --inventory IndiaFloodInventory.csv \
        --flooded-area District_FloodedArea.csv --impact District_FloodImpact.csv \
        [--rainfall-a weather_all.csv --rainfall-b weather_data.csv]

Without the rainfall files, daily rainfall is downloaded from the Open-Meteo archive.
Sources, licences and checksums are listed in docs/data_sources.md.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import CITIES, DATA_DIR

# In these inventory years day and month are swapped wherever both are <= 12.
# `swapped_years` recomputes the list from the data; the constant is a safety check.
EXPECTED_SWAPPED_YEARS = [2017, 2018, 2019, 2020]

# Longer entries are usually "whole month" or "whole season" summaries, so they do not
# say on which days flooding occurred.
MAX_PRECISE_DAYS = 10

# Copernicus DEM (GLO-90) elevation in metres returned by Open-Meteo for each city point
# and for points 0.01 degrees to the north, south, east and west.
ELEVATION_SAMPLES = {
    "Delhi": (217, 218, 216, 214, 221),
    "Mumbai": (9, 8, 9, 11, 9),
    "Bengaluru": (914, 924, 898, 917, 919),
    "Chennai": (10, 9, 10, 9, 8),
    "Kolkata": (12, 11, 12, 9, 7),
    "Hyderabad": (502, 500, 491, 494, 509),
    "Pune": (562, 535, 571, 562, 542),
    "Ahmedabad": (53, 52, 52, 50, 52),
    "Jaipur": (430, 438, 424, 432, 427),
    "Lucknow": (117, 108, 116, 118, 118),
}


def _parse(series: pd.Series, fmt: str) -> pd.Series:
    return pd.to_datetime(series, format=fmt, errors="coerce")


def swapped_years(inv: pd.DataFrame) -> list[int]:
    """Find years where the stated duration only fits if day and month are swapped."""
    years = []
    multi = inv[(inv["duration"] > 1) & inv["start_md"].notna()]
    for year, g in multi.groupby("year"):
        as_written = ((g["end_dm"] - g["start_dm"]).dt.days + 1 - g["duration"]).abs() <= 1
        swapped = ((g["end_md"].fillna(g["end_dm"]) - g["start_md"]).dt.days + 1 - g["duration"]).abs() <= 1
        if len(g) >= 8 and swapped.mean() > 0.8 and as_written.mean() < 0.2:
            years.append(int(year))
    return years


def load_inventory(path: str) -> pd.DataFrame:
    """Read the India Flood Inventory and repair its dates."""
    inv = pd.read_csv(path, encoding="utf-8-sig")
    inv.columns = [c.strip() for c in inv.columns]
    inv["year"] = inv["UEI"].str.extract(r"-(\d{4})-")[0].astype(int)
    inv["duration"] = pd.to_numeric(inv["Duration(Days)"], errors="coerce")
    for col, name in (("Start Date", "start"), ("End Date", "end")):
        inv[f"{name}_dm"] = _parse(inv[col], "%d/%m/%y %H:%M")
        inv[f"{name}_md"] = _parse(inv[col], "%m/%d/%y %H:%M")
    bad_years = swapped_years(inv)
    if bad_years != EXPECTED_SWAPPED_YEARS:
        raise ValueError(f"Unexpected set of day/month-swapped years: {bad_years}")
    swap = inv["year"].isin(bad_years)
    for name in ("start", "end"):
        inv[name] = inv[f"{name}_dm"].where(~swap, inv[f"{name}_md"].fillna(inv[f"{name}_dm"]))
    inv["date_repaired"] = inv["start"].ne(inv["start_dm"]) | inv["end"].ne(inv["end_dm"])
    return inv


def city_events(inv: pd.DataFrame) -> pd.DataFrame:
    """Keep rain- and flood-related events that name a covered city's district."""
    causes = inv["Main Cause"].fillna("").str.strip()
    landslide_only = causes.str.contains("landslide", case=False) & ~causes.str.contains(
        "rain|flood", case=False
    )
    frames = []
    for city in CITIES.values():
        named = inv["Districts"].fillna("").str.contains(city.district_pattern, case=False, regex=True)
        if city.name == "Delhi":  # Delhi's own districts ("North", "Central") omit the city name
            named |= inv["State"].fillna("").str.contains("delhi", case=False)
        e = inv[named & ~landslide_only & inv["start"].notna()].copy()
        e.insert(0, "city", city.name)
        frames.append(e)
    ev = pd.concat(frames, ignore_index=True)
    # The stated duration is used when an end date is missing or earlier than the start.
    fallback = ev["start"] + pd.to_timedelta(ev["duration"].fillna(1).clip(lower=1) - 1, unit="D")
    ev["end"] = ev["end"].where(ev["end"] >= ev["start"], fallback)
    ev["days"] = (ev["end"] - ev["start"]).dt.days + 1
    ev["day_precise"] = (ev["days"] <= MAX_PRECISE_DAYS) & (ev["start"].dt.year == ev["year"])
    out = ev.rename(columns={"UEI": "event_id", "Main Cause": "cause", "Districts": "districts", "State": "state"})
    for c in ("cause", "districts", "state"):
        out[c] = out[c].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    cols = ["city", "event_id", "start", "end", "days", "day_precise", "date_repaired", "cause", "districts", "state"]
    out = out[cols].sort_values(["city", "start", "event_id"])
    # From 2021 the inventory lists one event once per district. Entries for a city with the
    # same dates are merged, so that counts mean events and not rows.
    join = lambda v: "; ".join(dict.fromkeys(x for x in v if x))  # noqa: E731
    merged = out.groupby(["city", "start", "end", "days", "day_precise"], as_index=False).agg(
        {"event_id": join, "date_repaired": "any", "cause": join, "districts": join, "state": join}
    )
    return merged[cols].sort_values(["city", "start", "end"], ignore_index=True)


def load_rainfall(path_a: str | None, path_b: str | None) -> pd.DataFrame:
    """Daily rainfall 2000-2025, from two independent Open-Meteo downloads or the API."""
    if not path_a:
        from src.weather_api import fetch_archive

        frames = []
        for c in CITIES.values():
            d = fetch_archive(c.lat, c.lon, "2000-01-01", "2025-12-31")
            d.insert(1, "location", c.name)
            frames.append(d)
        return pd.concat(frames, ignore_index=True)

    a = pd.read_csv(path_a, parse_dates=["date"])
    a = a.rename(
        columns={
            "city": "location",
            "precipitation_sum": "rainfall_mm",
            "temperature_2m_mean": "temperature_c",
            "relative_humidity_2m_mean": "humidity_pct",
        }
    )[["date", "location", "rainfall_mm", "temperature_c", "humidity_pct"]]
    if not path_b:
        return a
    b = pd.read_csv(path_b)
    b["date"] = pd.to_datetime(b["date"], format="%d-%m-%Y")
    b["location"] = b["city"].replace({"Bangalore": "Bengaluru"})
    b = b.rename(columns={"precipitation_sum": "rainfall_mm"})
    # The second file reaches back to 2000. Use it only for cities where both downloads
    # agree on every overlapping day, i.e. where they sampled the same grid cell.
    both = a.merge(b, on=["date", "location"], suffixes=("", "_b"))
    agree = (both["rainfall_mm"] - both["rainfall_mm_b"]).abs().groupby(both["location"]).max()
    same = agree[agree < 0.05].index
    print("Extended back to 2000:", sorted(same))
    early = b[b["location"].isin(same) & (b["date"] < a["date"].min())]
    return pd.concat([early[["date", "location", "rainfall_mm"]], a], ignore_index=True)


def slope_percent(samples: tuple[int, ...], lat: float) -> float:
    """Central-difference slope over about 2 km, in percent."""
    _, n, s, e, w = samples
    dy = (n - s) / (2 * 0.01 * 111_320)
    dx = (e - w) / (2 * 0.01 * 111_320 * np.cos(np.radians(lat)))
    return round(100 * float(np.hypot(dx, dy)), 2)


def city_table(flooded_path: str, impact_path: str, events: pd.DataFrame) -> pd.DataFrame:
    """One row of environmental indicators per city."""
    names = {"Delhi": "New Delhi", "Ahmedabad": "Ahmadabad", "Bengaluru": "Bangalore"}
    fa = pd.read_csv(flooded_path).set_index("Dist_Name")
    im = pd.read_csv(impact_path).set_index("Dist_Name")
    rows = []
    for c in CITIES.values():
        d = names.get(c.name, c.name)
        rows.append(
            {
                "city": c.name,
                "state": c.state,
                "latitude": c.lat,
                "longitude": c.lon,
                "elevation_m": ELEVATION_SAMPLES[c.name][0],
                "slope_pct": slope_percent(ELEVATION_SAMPLES[c.name], c.lat),
                "district": d,
                "flooded_area_pct": round(float(fa.loc[d, "Corrected_Percent_Flooded_Area"]), 3),
                "population": int(im.loc[d, "Population"]),
                "mean_flood_duration_days": float(im.loc[d, "Mean_Flood_Duration"]),
                "recorded_events": int((events["city"] == c.name).sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inventory", required=True)
    p.add_argument("--flooded-area", required=True)
    p.add_argument("--impact", required=True)
    p.add_argument("--rainfall-a")
    p.add_argument("--rainfall-b")
    a = p.parse_args()

    events = city_events(load_inventory(a.inventory))
    events.to_csv(DATA_DIR / "flood_events.csv", index=False, date_format="%Y-%m-%d")
    rain = load_rainfall(a.rainfall_a, a.rainfall_b).sort_values(["location", "date"])
    if rain.duplicated(["location", "date"]).any():
        raise ValueError("Duplicate city-days in rainfall data")
    rain.to_csv(
        DATA_DIR / "rainfall_daily.csv.gz",
        index=False,
        date_format="%Y-%m-%d",
        compression={"method": "gzip", "mtime": 0},
    )
    city_table(a.flooded_area, a.impact, events).to_csv(DATA_DIR / "cities.csv", index=False)
    sample = rain[(rain["location"] == "Mumbai") & rain["date"].dt.year.between(2022, 2024)].copy()
    sample.insert(2, "latitude", CITIES["Mumbai"].lat)
    sample.insert(3, "longitude", CITIES["Mumbai"].lon)
    sample.to_csv(DATA_DIR / "sample_rainfall.csv", index=False, date_format="%Y-%m-%d")
    print(events.groupby("city").agg(n=("event_id", "size"), precise=("day_precise", "sum"), repaired=("date_repaired", "sum")))
    print(rain.groupby("location")["date"].agg(["min", "max", "size"]))


if __name__ == "__main__":
    main()
