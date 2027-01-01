import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src import database, ui
from src.config import CITIES, OPEN_STATUSES
from src.geospatial import distance_km, reports_near_route, route_map
from src.validation import ValidationError, parse_coordinates
from src.weather_api import ServiceUnavailable

DAYS = 14


def find(text: str) -> dict:
    p = parse_coordinates(text)
    if p:
        return {"label": f"{p[0]:.4f}, {p[1]:.4f}", "lat": p[0], "lon": p[1]}
    known = CITIES.get(text.strip().title())
    if known:
        return {"label": known.name, "lat": known.lat, "lon": known.lon}
    places = ui.find_places(text.strip())
    if not places:
        raise ValidationError(f"No place in India matches “{text.strip()}”. Add the city name or use coordinates.")
    return places[0]


def show(start: dict, end: dict, routes: list[dict]) -> None:
    reports = database.list_reports(ui.engine())
    recent = reports[reports["status"].isin(OPEN_STATUSES) & (reports["submitted_at"] >= pd.Timestamp(database.utcnow()) - pd.Timedelta(days=DAYS))]
    near = [reports_near_route(r["coords"], recent) for r in routes]
    st.markdown(f"From **{start['label']}** to **{end['label']}**")
    st.dataframe(pd.DataFrame([{"Route": i + 1, "Distance (km)": r["distance_km"], "Time without traffic (min)": r["minutes"], f"Unresolved reports within 250 m, past {DAYS} days": len(n)} for i, (r, n) in enumerate(zip(routes, near))]),
                 hide_index=True, width="stretch", column_config={"Distance (km)": st.column_config.NumberColumn(format="%.1f"), "Time without traffic (min)": st.column_config.NumberColumn(format="%.0f")})
    every = pd.concat(near).drop_duplicates("report_id")
    if every.empty:
        st.info("No recent community report with a shared position lies along these routes. That does not mean they are clear of water.")
    st_folium(route_map(routes, start, end, every), height=480, use_container_width=True, returned_objects=[], key="route_map")
    st.caption("S is the start and D the destination. Solid blue is the first route, dashed grey the alternatives, purple dots community reports. Routes by the OSRM demo server. Map data © OpenStreetMap contributors.")


ui.page("Route Information", "Compare driving routes and see recent community reports beside them.")
st.warning("This does not know about current flooding, closures or traffic, and never means a route is safe. Do not drive or walk through floodwater.", icon=":material/warning:")
with st.form("route_form"):
    a, b = st.columns(2)
    origin = a.text_input("From", placeholder="Dadar, Mumbai", max_chars=120)
    target = b.text_input("To", placeholder="Andheri, Mumbai", max_chars=120)
    go = st.form_submit_button("Show routes", type="primary")
if go:
    st.session_state.pop("route", None)
    try:
        if not origin.strip() or not target.strip():
            raise ValidationError("Enter both a start and a destination.")
        p, q = find(origin), find(target)
        km = distance_km((p["lat"], p["lon"]), (q["lat"], q["lon"]))
        if km > 300:
            raise ValidationError(f"These places are {km:,.0f} km apart. This page is for trips of up to 300 km.")
        if km < 0.05:
            raise ValidationError("The start and destination are the same place.")
        st.session_state["route"] = (p, q, ui.find_routes((p["lat"], p["lon"]), (q["lat"], q["lon"])))
    except ValidationError as exc:
        st.error(str(exc))
    except ServiceUnavailable as exc:
        st.error(f"{exc} Route information is not available right now.", icon=":material/cloud_off:")
if st.session_state.get("route"):
    show(*st.session_state["route"])
