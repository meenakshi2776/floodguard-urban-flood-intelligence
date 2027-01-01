"""Streamlit building blocks shared by the pages."""
from __future__ import annotations

import datetime as dt
import os

import pandas as pd
import streamlit as st

from src import charts, database, data_loader, risk_prediction, weather_api
from src.config import APP_NAME, AUTHOR, AUTHOR_URL, CITIES, DISCLAIMER, NO_DATA
from src.geospatial import RISK_STYLE

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

CSS = """
<style>
.block-container {max-width: 1120px; padding-top: 3.2rem; padding-bottom: 2rem;}
h1 {letter-spacing: -0.01em; padding-bottom: .2rem;}
.fg-lede {font-size: 1.08rem; line-height: 1.55; color: #33475B; max-width: 68ch; margin: 0 0 1.1rem;}
.fg-risk {border-left: 6px solid var(--c); background: #F1F5F8; padding: 1rem 1.25rem; margin: .4rem 0 1rem;}
.fg-risk b {font-family: "IBM Plex Sans Condensed", sans-serif; font-size: 1.9rem; line-height: 1.15; display: block;}
.fg-risk b span {color: var(--c); margin-right: .35rem;}
.fg-risk p {margin: .35rem 0 0; max-width: 68ch;}
.fg-legend {display: flex; flex-wrap: wrap; gap: .3rem 1.3rem; font-size: .92rem; margin: .2rem 0 .6rem;}
.fg-legend i {font-style: normal; margin-right: .35rem;}
[data-testid="stMarkdownContainer"] table {display: block; overflow-x: auto;}
.fg-foot a {color: #1A5F99;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {color: #55636F; opacity: 1;}
.fg-foot {border-top: 1px solid #D5DEE6; margin-top: 2.6rem; padding-top: .9rem; font-size: .86rem; line-height: 1.5; color: #55636F;}
.fg-id {font-family: "IBM Plex Sans Condensed", sans-serif; font-weight: 700; font-size: 1.7rem; letter-spacing: .02em;}
@media (max-width: 640px) {.block-container {padding-top: 2.6rem;} h1 {font-size: 1.9rem !important;}}
</style>
"""


def page(title: str, lede: str) -> None:
    """Page title, one-sentence purpose and shared styles."""
    st.html(CSS)
    st.title(title, anchor=False)
    st.html(f'<p class="fg-lede">{lede}</p>')


def footer() -> None:
    st.html(
        f'<div class="fg-foot">{DISCLAIMER}<br>Rainfall: <a href="https://open-meteo.com/">Weather data by Open-Meteo.com</a> (CC BY 4.0). '
        'Flood events: <a href="https://doi.org/10.5281/zenodo.11069835">India Flood Inventory-Impacts v2</a>, IIT Delhi and IMD (CC BY 4.0).'
        f'<br>{APP_NAME} is created and maintained by <a href="{AUTHOR_URL}">{AUTHOR}</a>.</div>'
    )


def chart(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=charts.CONFIG, theme=None, key=key)


def secret(name: str) -> str | None:
    """Environment variable first, then Streamlit secrets. Missing secrets are fine."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets.get(name)
    except Exception:  # Streamlit raises when no secrets file exists at all
        return None


@st.cache_resource(show_spinner="Opening the report database")
def _connect(url: str | None):
    """Returns (engine, persistent). Falls back to SQLite if the database is unreachable."""
    if url:
        try:
            return database.make_engine(url), True
        except Exception as exc:  # the app must stay usable if the database is down
            print(f"Report database unavailable: {type(exc).__name__}")  # no URL: it holds a password
    return database.make_engine(), False


def engine():
    return _connect(secret("DATABASE_URL"))[0]


def storage_notice() -> None:
    url = secret("DATABASE_URL")
    if _connect(url)[1]:
        return
    if url:
        st.error("The permanent report database cannot be reached. Reports are going to temporary storage and may be lost.", icon=":material/database_off:")
    else:
        st.info("This is a public demo with temporary storage. Reports are erased whenever the app restarts or is updated.", icon=":material/database:")


rainfall = st.cache_data(data_loader.load_rainfall, show_spinner="Loading rainfall")
events = st.cache_data(data_loader.load_events, show_spinner=False)
cities = st.cache_data(data_loader.load_cities, show_spinner=False)


@st.cache_data(show_spinner="Scoring past days")
def scored_history() -> pd.DataFrame:
    s = risk_prediction.score_days(data_loader.load_rainfall())
    return s[["date", "location", "rain_1d", "rain_3d", "rain_7d", "rain_30d", "probability", "risk"]]


@st.cache_data(ttl=3600, show_spinner="Getting recent rainfall from Open-Meteo")
def recent_rain(lat: float, lon: float, today: dt.date):
    return weather_api.fetch_recent(lat, lon, today)


@st.cache_data(ttl=24 * 3600, max_entries=200, show_spinner="Getting rainfall history")
def history(lat: float, lon: float, start: str, end: str):
    return weather_api.fetch_history(lat, lon, start, end)


@st.cache_data(ttl=12 * 3600, max_entries=20, show_spinner="Getting the latest rainfall")
def _since_bundle(lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
    return weather_api.fetch_archive(lat, lon, start, end)


def rainfall_to_date(city: str) -> tuple[pd.DataFrame, bool]:
    """Bundled rainfall plus everything since, from the same archive. False if offline."""
    d = rainfall()
    d = d[d["location"] == city]
    start, end = d["date"].max().date() + dt.timedelta(days=1), today_ist() - dt.timedelta(days=1)
    if start > end:
        return d, True
    try:
        new = _since_bundle(CITIES[city].lat, CITIES[city].lon, str(start), str(end)).dropna(subset=["rainfall_mm"])
    except weather_api.ServiceUnavailable:
        return d, False
    return pd.concat([d, new.assign(location=city)], ignore_index=True), True


@st.cache_data(ttl=7 * 24 * 3600, max_entries=500, show_spinner="Searching")
def find_places(query: str) -> list[dict]:
    return weather_api.geocode(query)


@st.cache_data(ttl=6 * 3600, max_entries=200, show_spinner="Finding routes")
def find_routes(a: tuple[float, float], b: tuple[float, float]) -> list[dict]:
    return weather_api.fetch_routes(a, b)


def today_ist() -> dt.date:
    return dt.datetime.now(IST).date()


def to_ist(utc: pd.Timestamp) -> str:
    return (pd.Timestamp(utc) + pd.Timedelta(hours=5, minutes=30)).strftime("%d %b %Y, %H:%M IST")


def risk_card(risk: str, body: str) -> None:
    s = RISK_STYLE[risk]
    st.html(f'<div class="fg-risk" style="--c:{s["color"]}"><b><span aria-hidden="true">{s["symbol"]}</span>{risk}</b><p>{body}</p></div>')


def risk_legend(extra: str = "") -> None:
    items = "".join(f'<span><i style="color:{s["color"]}" aria-hidden="true">{s["symbol"]}</i>{n}</span>' for n, s in RISK_STYLE.items())
    st.html(f'<div class="fg-legend" role="note" aria-label="Map legend">{items}{extra}</div>')


def band_meaning(risk: str) -> str:
    """What the category meant in the test years, in plain words."""
    if risk == NO_DATA:
        return "There is not enough rainfall history for this place and date, so no estimate is given."
    m = risk_prediction.load_metrics()
    b = next(x for x in m["test_bands"] if x["band"] == risk)
    return (f"In the 2020–2023 test years, {b['event_days']} of {b['days']:,} city-days in this category had a recorded flood event, "
            f"about 1 in {round(1 / b['event_rate']):,}.")


def download(df: pd.DataFrame, name: str, label: str = "Download as CSV") -> None:
    st.download_button(label, df.to_csv(index=False).encode(), name, "text/csv", icon=":material/download:")
