import pandas as pd
import pytest

from src.config import NO_DATA
from src.data_loader import load_cities
from src.geospatial import distance_km, nearest_city, reports_near_route, risk_map
from src.validation import ValidationError, parse_coordinates, validate_coordinates


def test_coordinates():
    assert validate_coordinates(None, None) is None
    assert validate_coordinates(18.52, 73.86) == (18.52, 73.86)
    for bad in [(91, 0), (0, 181), (0, 0), (10, None), (float("nan"), 5)]:
        with pytest.raises(ValidationError):
            validate_coordinates(*bad)


def test_parse_coordinates():
    assert parse_coordinates("12.98, 80.22") == (12.98, 80.22)
    assert parse_coordinates("Velachery") is None
    with pytest.raises(ValidationError):
        parse_coordinates("120, 80")


def test_distance_and_nearest():
    assert distance_km((19.08, 72.88), (18.52, 73.86)) == pytest.approx(120, abs=3)
    name, km = nearest_city(18.60, 73.90)
    assert name == "Pune" and km < 12


def reports(**kw):
    base = {"report_id": "FG-260101-AAAAAA", "category": "Road waterlogging", "city": "Pune", "status": "Submitted", "submitted_at": pd.Timestamp("2026-01-01")}
    return pd.DataFrame([{**base, **kw}])


def test_reports_near_route():
    route = [[73.85, 18.52], [73.87, 18.52]]
    assert len(reports_near_route(route, reports(latitude=18.521, longitude=73.86))) == 1  # about 110 m
    assert reports_near_route(route, reports(latitude=18.53, longitude=73.86)).empty  # about 1.1 km
    assert reports_near_route(route, reports(latitude=None, longitude=None)).empty


def test_streamlit_map_script_sets_risk_icons():
    from streamlit_folium import _get_map_string

    c = load_cities().head(3).assign(risk=["Low Risk", "High Risk", NO_DATA], rain_1d=1.0, rain_3d=1.0, rain_30d=1.0, events=1)
    assert _get_map_string(risk_map(c, None, None, "x")).count(".setIcon(") == 3


def test_map_shows_missing_data_and_escapes_text():
    c = load_cities().head(2).assign(risk=[NO_DATA, "High Risk"], rain_1d=[None, 90.0], rain_3d=[None, 120.0], rain_30d=[None, 300.0], events=[1, 2])
    page = risk_map(c, c, reports(latitude=18.5, longitude=73.8, category="<script>alert(1)</script>"), "1 Jan 2024").get_root().render()
    assert NO_DATA in page and "High Risk" in page and "no data" in page
    assert "<td><script>" not in page
