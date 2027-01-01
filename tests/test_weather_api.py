"""The services are faked here, using replies recorded from the real ones."""
import datetime as dt

import pytest
import requests

from src import weather_api as w

ARCHIVE = {"elevation": 9.0, "daily": {"time": ["2019-07-01", "2019-07-02"], "precipitation_sum": [36.6, 26.3]}}
LIMIT = {"error": True, "reason": "Daily API request limit exceeded. Please try again tomorrow."}
NASA = {"properties": {"parameter": {"PRECTOTCORR": {"20190701": 94.36, "20190702": -999.0}, "T2M": {"20190701": 28.0, "20190702": 27.0}, "RH2M": {"20190701": 88.0, "20190702": 90.0}}}, "header": {"fill_value": -999.0}}
OSRM = {"code": "Ok", "routes": [{"distance": 10799, "duration": 670.8, "geometry": {"coordinates": [[72.87, 19.07], [72.84, 19.12]]}}]}


class Reply:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.ok = body, status, status < 400

    def json(self):
        return self.body


def serve(monkeypatch, table):
    def get(url, **_):
        for key, reply in table.items():
            if key in url:
                if isinstance(reply, Exception):
                    raise reply
                return reply
        raise AssertionError(url)

    monkeypatch.setattr(requests, "get", get)


def test_archive(monkeypatch):
    serve(monkeypatch, {"archive-api": Reply(ARCHIVE)})
    d, source = w.fetch_history(19.08, 72.88, "2019-07-01", "2019-07-02")
    assert d["rainfall_mm"].tolist() == [36.6, 26.3] and d.attrs["elevation_m"] == 9 and source == "Open-Meteo"


def test_quota_falls_back_to_nasa(monkeypatch):
    serve(monkeypatch, {"archive-api": Reply(LIMIT, 429), "power.larc": Reply(NASA)})
    d, source = w.fetch_history(19.08, 72.88, "2019-07-01", "2019-07-02")
    assert source == "NASA POWER" and d["rainfall_mm"].iloc[0] == 94.36 and d["rainfall_mm"].isna().iloc[1]


def test_recent_falls_back_to_archive_and_marks_forecast(monkeypatch):
    serve(monkeypatch, {"/v1/forecast": Reply(ARCHIVE)})
    d, _ = w.fetch_recent(19, 72, dt.date(2019, 7, 2))
    assert d["is_forecast"].tolist() == [False, True]
    serve(monkeypatch, {"/v1/forecast": Reply(LIMIT, 429), "archive-api": Reply(ARCHIVE)})
    d, source = w.fetch_recent(19, 72, dt.date(2019, 7, 3))
    assert "archive" in source and not d["is_forecast"].any()


def test_network_failure_has_a_readable_message(monkeypatch):
    serve(monkeypatch, {"http": requests.ConnectionError("boom")})
    with pytest.raises(w.ServiceUnavailable, match="did not respond"):
        w.fetch_routes((19, 72), (19.1, 72.1))


def test_geocode_falls_back_to_osm(monkeypatch):
    serve(monkeypatch, {"geocoding-api": Reply({}), "nominatim": Reply([{"display_name": "Velachery, Chennai", "lat": "12.98", "lon": "80.22"}])})
    assert w.geocode("Velachery") == [{"label": "Velachery, Chennai", "lat": 12.98, "lon": 80.22}]


def test_routes(monkeypatch):
    serve(monkeypatch, {"osrm": Reply(OSRM)})
    r = w.fetch_routes((19.07, 72.87), (19.12, 72.84))[0]
    assert round(r["distance_km"], 1) == 10.8 and round(r["minutes"]) == 11
