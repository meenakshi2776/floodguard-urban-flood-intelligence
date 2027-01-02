import datetime as dt

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src import database, risk_prediction, ui
from src.config import NO_DATA, RISK_LEVELS
from src.geospatial import REPORT_COLOR, risk_map
from src.weather_api import ServiceUnavailable


def scores_for(day: pd.Timestamp) -> pd.DataFrame:
    """Scores for one past day. Dates after the bundled file are fetched from the archive."""
    if day <= ui.rainfall()["date"].max():
        s = ui.scored_history()
        return s[s["date"] == day]
    with st.spinner("Getting rainfall for ten cities"):
        rain = pd.concat([ui.rainfall_to_date(c)[0] for c in ui.cities()["city"]], ignore_index=True)
    s = risk_prediction.score_days(rain[rain["date"].between(day - pd.Timedelta(days=60), day)]) if (rain["date"] == day).any() else ui.scored_history().iloc[:0]
    s = s[s["date"] == day]
    if s.empty:
        st.info("No rainfall is available for this date yet. The archive runs a few days behind, and its free quota can run out. Pick an earlier date, or choose Latest available day.", icon=":material/cloud_off:")
    return s


def recent_scores(today: dt.date) -> tuple[pd.DataFrame, pd.Timestamp] | None:
    """Score the latest past day for every city from live data."""
    frames = []
    for c in ui.cities().itertuples():
        try:
            d, _ = ui.recent_rain(c.latitude, c.longitude, today)
            frames.append(d[~d["is_forecast"]].assign(location=c.city))
        except ServiceUnavailable as exc:
            last_error = exc
    if not frames:
        st.error(f"{last_error} Showing a past date instead.", icon=":material/cloud_off:")
        return None
    s = risk_prediction.score_days(pd.concat(frames, ignore_index=True))
    day = s.loc[s["risk"] != NO_DATA, "date"].max()
    return s[s["date"] == day], day


ui.page("Interactive Risk Map", "Estimated risk for each city on a day you choose, with the flood record and community reports around it.")
cities = ui.cities()
a, b, c = st.columns([1.1, 1.4, 1.5])
mode = a.selectbox("Show", ["A past date", "Latest available day"])
if mode == "A past date":
    last = ui.today_ist() - dt.timedelta(days=1)
    day = pd.Timestamp(a.date_input("Date", dt.date(2022, 7, 11), min_value=dt.date(2000, 1, 31), max_value=last, format="DD/MM/YYYY"))
    scored = scores_for(day)
else:
    live = recent_scores(ui.today_ist())
    scored, day = live if live else (scores_for(pd.Timestamp("2022-07-11")), pd.Timestamp("2022-07-11"))
names = b.multiselect("Cities", cities["city"].tolist(), placeholder="All cities")
levels = b.multiselect("Risk categories", [*RISK_LEVELS, NO_DATA], placeholder="All categories")
layers = c.multiselect("Extra layers", ["Recorded flood events", "Community reports"], default=["Recorded flood events", "Community reports"])

data = cities.merge(scored.drop(columns="date"), left_on="city", right_on="location", how="left")
data["risk"] = data["risk"].fillna(NO_DATA)
data["events"] = data["recorded_events"]
if names:
    data = data[data["city"].isin(names)]
if levels:
    data = data[data["risk"].isin(levels)]
reports = database.list_reports(ui.engine())
if names:
    reports = reports[reports["city"].isin(names)]
mapped = reports.dropna(subset=["latitude", "longitude"])

ui.risk_legend('<span><i style="color:#1F6FB2" aria-hidden="true">◯</i>Recorded events, larger means more</span>'
               f'<span><i style="color:{REPORT_COLOR}" aria-hidden="true">●</i>Community report (small, unverified)</span>')
if data.empty:
    st.info("No city matches these filters. Clear a filter to see markers.")
st_folium(
    risk_map(data, data if "Recorded flood events" in layers else None, mapped if "Community reports" in layers else None, f"{day:%d %b %Y}"),
    height=560, use_container_width=True, returned_objects=[], key="risk_map",
)
st.caption(f"{len(mapped)} of {len(reports)} community reports can be shown: only those whose reporter gave coordinates and agreed to share them. "
           "City markers are estimates for the whole city from one rainfall point. Map data © OpenStreetMap contributors.")

st.subheader("Same information as a table", anchor=False)
table = data[["city", "risk", "rain_1d", "rain_3d", "rain_30d", "events"]].rename(
    columns={"city": "City", "risk": "Risk category", "rain_1d": "Rain that day (mm)", "rain_3d": "3-day rain (mm)", "rain_30d": "30-day rain (mm)", "events": "Recorded events, 1967–2023"})
st.dataframe(table, hide_index=True, width="stretch", column_config={k: st.column_config.NumberColumn(format="%.1f") for k in table.columns if "mm" in k})
