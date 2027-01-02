"""Run every page in Streamlit's own test harness."""
import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import database, ui, weather_api

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted(p.name for p in (ROOT / "app_pages").glob("*.py"))


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Temporary database, no secrets, no network."""
    monkeypatch.setattr(database, "DEFAULT_SQLITE", tmp_path / "app.db")
    for name in ("DATABASE_URL", "ADMIN_PASSWORD_HASH"):
        monkeypatch.delenv(name, raising=False)

    def offline(*_, **__):
        raise weather_api.ServiceUnavailable("The service did not respond.")

    monkeypatch.setattr(weather_api, "_get", offline)
    # Links resolve only when the app starts from app.py; test_page_links checks their targets.
    monkeypatch.setattr(st, "page_link", lambda *a, **k: None)
    ui._connect.clear()
    ui.recent_rain.clear()
    yield
    ui._connect.clear()


def run(name: str) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app_pages" / name), default_timeout=90).run()
    assert not at.exception, at.exception
    return at


def test_entry_point():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception and at.title[0].value == "FloodGuard"


@pytest.mark.parametrize("name", PAGES)
def test_page_loads_offline(name):
    assert run(name).title


def test_page_links_point_to_registered_pages():
    registered = set(re.findall(r'st\.Page\("(app_pages/[^"]+)"', (ROOT / "app.py").read_text()))
    assert registered == {f"app_pages/{n}" for n in PAGES}
    for name in PAGES:
        assert set(re.findall(r'page_link\("([^"]+)"', (ROOT / "app_pages" / name).read_text())) <= registered


def test_offline_live_mode_explains_itself():
    at = run("2_Flood_Risk_Prediction.py")
    at.segmented_control[0].set_value("Recent days and forecast").run()
    assert not at.exception and "did not respond" in at.error[0].value


def test_what_if():
    at = run("2_Flood_Risk_Prediction.py")
    at.segmented_control[0].set_value("What if it rains…").run()
    at.number_input[0].set_value(400.0).run()
    assert not at.exception and not at.error


def test_bad_database_url_falls_back(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody:secret@127.0.0.1:1/none")
    ui._connect.clear()
    at = run("5_Track_Reports.py")
    assert any("temporary storage" in e.value for e in at.error)
    assert not any("secret" in e.value for e in at.error)


def test_no_secrets_in_source():
    for p in [*ROOT.glob("*.py"), *ROOT.glob("src/*.py"), *ROOT.glob("app_pages/*.py"), *ROOT.glob("training/*.py")]:
        text = p.read_text()
        assert not re.search(r"postgres(ql)?://\w+:\w+@|(api_key|token|password)\s*=\s*[\"'][^\"']+[\"']", text, re.I), p.name


def test_route_search_shows_routes(monkeypatch):
    """Submit the form with the services faked; the reply has the shape OSRM returns."""
    places = {"dadar,Mumbai": (19.018, 72.843), "andheri,mumbai": (19.119, 72.847)}
    monkeypatch.setattr(weather_api, "geocode", lambda q, limit=5: [{"label": q, "lat": places[q][0], "lon": places[q][1]}])
    route = {"distance_km": 14.2, "minutes": 21.0, "coords": [[72.843, 19.018], [72.845, 19.07], [72.847, 19.119]]}
    monkeypatch.setattr(weather_api, "fetch_routes", lambda a, b: [route])
    ui.find_places.clear()
    ui.find_routes.clear()
    at = run("11_Route_Information.py")
    at.text_input[0].set_value("dadar,Mumbai")
    at.text_input[1].set_value("andheri,mumbai")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert at.dataframe[0].value["Distance (km)"].tolist() == [14.2]


def test_form_keys_do_not_clash_with_session_state():
    for name in PAGES:
        text = (ROOT / "app_pages" / name).read_text()
        forms = set(re.findall(r'st\.form\("([^"]+)"', text))
        state = set(re.findall(r'session_state(?:\.get\(|\.pop\(|\[)"([^"]+)"', text))
        assert not forms & state, (name, forms & state)


def test_dates_after_the_bundled_file(monkeypatch):
    """Past-date pages continue into days fetched from the archive."""
    import datetime as dt

    import pandas as pd

    monkeypatch.setattr(ui, "today_ist", lambda: dt.date(2026, 8, 1))
    monkeypatch.setattr(weather_api, "fetch_archive", lambda lat, lon, a, b: pd.DataFrame({"date": pd.date_range(a, b), "rainfall_mm": 12.0}))
    ui._since_bundle.clear()
    at = run("2_Flood_Risk_Prediction.py")
    assert at.date_input[0].max == dt.date(2026, 7, 31)
    at.date_input[0].set_value(dt.date(2026, 7, 25)).run()
    assert not at.exception and at.subheader[0].value == "What moved this estimate"
    at = run("3_Interactive_Risk_Map.py")
    at.date_input[0].set_value(dt.date(2026, 7, 25)).run()
    table = at.dataframe[0].value
    assert not at.exception and len(table) == 10 and (table["Rain that day (mm)"] == 12).all()
    ui._since_bundle.clear()


def test_new_dates_offline_are_explained():
    ui._since_bundle.clear()
    at = run("2_Flood_Risk_Prediction.py")
    assert any("dates stop at 31 December 2025" in i.value for i in at.info)
    at = run("3_Interactive_Risk_Map.py")
    at.date_input[0].set_value(at.date_input[0].max).run()
    assert not at.exception and any("No rainfall is available" in i.value for i in at.info)
