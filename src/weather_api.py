"""Clients for the open web services FloodGuard uses. None needs an API key.

The free services are shared by every app on the same host, so a call can fail because
someone else used the quota. Callers must handle ServiceUnavailable and keep working.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import requests

TIMEOUT = 15
HEADERS = {"User-Agent": "FloodGuard/1.0 (+https://github.com/meenakshi2776/floodguard-urban-flood-intelligence)"}
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
NASA_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSRM_URL = "https://router.project-osrm.org/route/v1/driving"


class ServiceUnavailable(RuntimeError):
    """An outside service failed. The message is safe to show in the app."""


def _get(url: str, params: dict, service: str):
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        body = r.json()
    except (requests.RequestException, ValueError) as exc:
        raise ServiceUnavailable(f"{service} did not respond.") from exc
    if r.status_code == 429 or (isinstance(body, dict) and "limit exceeded" in str(body.get("reason", "")).lower()):
        raise ServiceUnavailable(f"{service}'s free daily quota is used up for this server. Try again later.")
    if not r.ok or (isinstance(body, dict) and body.get("error") is True):
        raise ServiceUnavailable(f"{service} could not answer this request (status {r.status_code}).")
    return body


def _open_meteo_frame(body: dict) -> pd.DataFrame:
    d = body["daily"]
    out = pd.DataFrame({"date": pd.to_datetime(d["time"]), "rainfall_mm": d["precipitation_sum"]})
    if "temperature_2m_mean" in d:
        out["temperature_c"] = d["temperature_2m_mean"]
    if "relative_humidity_2m_mean" in d:
        out["humidity_pct"] = d["relative_humidity_2m_mean"]
    out.attrs["elevation_m"] = body.get("elevation")
    return out


def fetch_archive(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Historical daily weather from Open-Meteo (ERA5 and ECMWF reanalysis)."""
    body = _get(
        ARCHIVE_URL,
        {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "timezone": "auto",
         "daily": "precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean"},
        "Open-Meteo",
    )
    return _open_meteo_frame(body)


def fetch_nasa_power(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    """Historical daily rainfall from NASA POWER (MERRA-2 corrected precipitation)."""
    body = _get(
        NASA_URL,
        {"latitude": lat, "longitude": lon, "start": start.replace("-", ""), "end": end.replace("-", ""),
         "parameters": "PRECTOTCORR,T2M,RH2M", "community": "AG", "format": "JSON"},
        "NASA POWER",
    )
    p = pd.DataFrame(body["properties"]["parameter"])
    p = p.mask(p == body.get("header", {}).get("fill_value", -999.0))
    p.index = pd.to_datetime(p.index, format="%Y%m%d")
    p = p.rename(columns={"PRECTOTCORR": "rainfall_mm", "T2M": "temperature_c", "RH2M": "humidity_pct"})
    return p.rename_axis("date").reset_index()


def fetch_history(lat: float, lon: float, start: str, end: str) -> tuple[pd.DataFrame, str]:
    """Open-Meteo first, NASA POWER as the fallback. Returns the data and its source."""
    try:
        return fetch_archive(lat, lon, start, end), "Open-Meteo"
    except ServiceUnavailable:
        return fetch_nasa_power(lat, lon, start, end), "NASA POWER"


def fetch_recent(lat: float, lon: float, today: dt.date) -> tuple[pd.DataFrame, str]:
    """The past 70 days, plus a 7-day forecast when the forecast service is available.

    Adds `is_forecast`. Only Open-Meteo is used: the risk model was trained on it, and
    NASA POWER rainfall for the same place and day can differ by a factor of two.
    """
    try:
        body = _get(
            FORECAST_URL,
            {"latitude": lat, "longitude": lon, "daily": "precipitation_sum", "past_days": 70,
             "forecast_days": 8, "timezone": "auto"},
            "Open-Meteo",
        )
        d, source = _open_meteo_frame(body), "Open-Meteo forecast service"
    except ServiceUnavailable:
        start, end = today - dt.timedelta(days=75), today - dt.timedelta(days=1)
        d, source = fetch_archive(lat, lon, str(start), str(end)), "Open-Meteo archive (no forecast)"
    d = d.dropna(subset=["rainfall_mm"]).reset_index(drop=True)
    d["is_forecast"] = d["date"].dt.date >= today
    return d, source


def geocode(query: str, limit: int = 5) -> list[dict]:
    """Find places in India by name."""
    places: list[dict] = []
    try:
        body = _get(GEOCODE_URL, {"name": query, "count": 10, "language": "en", "format": "json"}, "Open-Meteo geocoding")
        places = [
            {"label": ", ".join(dict.fromkeys(x for x in (r["name"], r.get("admin2"), r.get("admin1")) if x)),
             "lat": r["latitude"], "lon": r["longitude"]}
            for r in body.get("results", []) if r.get("country_code") == "IN"
        ]
    except ServiceUnavailable:
        pass
    if not places:  # GeoNames has towns; OpenStreetMap also has neighbourhoods
        body = _get(NOMINATIM_URL, {"q": query, "format": "json", "limit": limit, "countrycodes": "in"}, "OpenStreetMap search")
        places = [{"label": r["display_name"], "lat": float(r["lat"]), "lon": float(r["lon"])} for r in body]
    return places[:limit]


def fetch_routes(start: tuple[float, float], end: tuple[float, float]) -> list[dict]:
    """Driving routes from the public OSRM server: geometry, distance and free-flow time."""
    path = f"{OSRM_URL}/{start[1]:.6f},{start[0]:.6f};{end[1]:.6f},{end[0]:.6f}"
    body = _get(path, {"overview": "full", "geometries": "geojson", "alternatives": "true"}, "The OSRM routing service")
    if body.get("code") != "Ok":
        raise ServiceUnavailable("No driving route was found between these places.")
    return [
        {"distance_km": r["distance"] / 1000, "minutes": r["duration"] / 60, "coords": r["geometry"]["coordinates"]}
        for r in body["routes"]
    ]
