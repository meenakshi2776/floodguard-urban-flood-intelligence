import datetime as dt

import pandas as pd
import streamlit as st

from src import analytics, charts, risk_prediction, ui
from src.config import CITIES, NO_DATA
from src.geospatial import COVERAGE_KM, nearest_city
from src.validation import ValidationError, parse_coordinates
from src.weather_api import ServiceUnavailable


def choose() -> dict | None:
    text = st.text_input("City, locality or coordinates", placeholder="Velachery, Chennai or 12.9815, 80.2180", max_chars=120, width=520)
    st.caption("Names are looked up with Open-Meteo or OpenStreetMap. Searches are not stored, and your device location is never used.")
    if not text.strip():
        return None
    try:
        point = parse_coordinates(text)
        if point:
            return {"label": f"{point[0]:.4f}, {point[1]:.4f}", "lat": point[0], "lon": point[1]}
        known = CITIES.get(text.strip().title())
        if known:
            return {"label": f"{known.name}, {known.state}", "lat": known.lat, "lon": known.lon}
        places = ui.find_places(text.strip())
    except ValidationError as exc:
        st.error(str(exc))
        return None
    except ServiceUnavailable as exc:
        st.error(f"{exc} You can still enter coordinates, or one of the ten covered cities.", icon=":material/cloud_off:")
        return None
    if not places:
        st.warning("No place in India matches that. Check the spelling, or add the city name.")
        return None
    return st.selectbox("Matches", places, format_func=lambda p: p["label"], width=520)


def show(p: dict) -> None:
    city, km = nearest_city(p["lat"], p["lon"])
    covered = km <= COVERAGE_KM
    st.header(p["label"].split(",")[0] if "," in p["label"] and not parse_coordinates(p["label"]) else p["label"], anchor=False)
    if covered:
        rain = ui.rainfall()
        last = rain.loc[rain["location"] == city, "date"].max()
        row = risk_prediction.score_latest(rain, last, city)
        n = int((ui.events()["city"] == city).sum())
        ui.risk_card(row["risk"], f"Latest bundled estimate for {city} as a whole ({last:%d %B %Y}), whose centre is {km:.0f} km away. {n} flood events naming the city are on record for 1967–2023.")
        st.page_link("app_pages/2_Flood_Risk_Prediction.py", label=f"Estimate another day for {city}", icon=":material/flood:")
    else:
        ui.risk_card(NO_DATA, f"The risk model covers ten cities. The nearest, {city}, is {km:,.0f} km away, too far to borrow its estimate. Rainfall history is shown below.")
    end = ui.today_ist() - dt.timedelta(days=7)
    start = dt.date(end.year - 4, 1, 1)
    try:
        d, source = ui.history(round(p["lat"], 2), round(p["lon"], 2), str(start), str(end))
    except ServiceUnavailable as exc:
        if not covered:
            st.error(f"{exc} Rainfall for this place cannot be shown right now.", icon=":material/cloud_off:")
            return
        st.warning(f"{exc} Showing the bundled rainfall for {city} instead.", icon=":material/cloud_off:")
        d, source = ui.rainfall().query("location == @city and date >= '2021-01-01'"), f"bundled data for {city}"
    elevation = d.attrs.get("elevation_m")
    s = analytics.rainfall_summary(d)
    years = (d["date"].max() - d["date"].min()).days / 365.25
    k = st.columns(4)
    k[0].metric("Average rain per year", f"{s['total'] / years:,.0f} mm")
    k[1].metric("Heavy-rain days", s["heavy_days"], help="Days with 64.5 mm or more in the period shown.")
    k[2].metric("Wettest day", f"{s['max_mm']:.0f} mm" if s["max_mm"] is not None else "Unknown", help=f"{s['max_date']:%d %B %Y}" if s["max_date"] is not None else None)
    k[3].metric("Elevation", f"{elevation:.0f} m" if elevation is not None else "Unknown")
    ui.chart(charts.monthly_rain(analytics.monthly_table(d)))
    st.caption(f"Historical rainfall, {d['date'].min():%d %b %Y} to {d['date'].max():%d %b %Y}. Source: {source}. An area average, not a rain gauge.")
    ui.download(pd.DataFrame(d), "location_rainfall.csv")


ui.page("Location Lookup", "See recent rainfall history for any place in India, and whether FloodGuard has a risk estimate for it.")
place = choose()
if place:
    show(place)
