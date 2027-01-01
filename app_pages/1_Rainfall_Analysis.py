import pandas as pd
import streamlit as st

from src import analytics, charts, ui
from src.config import DATA_DIR
from src.preprocessing import clean_rainfall, read_csv
from src.validation import ValidationError

LEVEL_ICON = {"warning": ":material/warning:", "info": ":material/info:"}


def upload() -> pd.DataFrame | None:
    left, right = st.columns([3, 2], gap="large", vertical_alignment="bottom")
    with left:
        file = st.file_uploader("Rainfall CSV, up to 10 MB", type=["csv"])
    with right:
        st.caption("Needs a date and a rainfall column in mm. Location, latitude, longitude, temperature and humidity are optional. The file is read in memory and not saved.")
        st.download_button("Download an example file", (DATA_DIR / "sample_rainfall.csv").read_bytes(), "sample_rainfall.csv", "text/csv", icon=":material/download:")
    if file is None:
        st.info("Choose a file to see its analysis, or switch to the bundled city data above.")
        return None
    try:
        checked = clean_rainfall(read_csv(file.getvalue()))
    except ValidationError as exc:
        st.error(str(exc), icon=":material/error:")
        return None
    warnings = sum(i.level == "warning" for i in checked.issues)
    with st.expander(f"Data check: {len(checked.data):,} usable rows, {len(checked.set_aside):,} set aside, {warnings} warning(s)", expanded=bool(warnings)):
        for i in checked.issues:
            st.markdown(f"{LEVEL_ICON[i.level]} {i.message}")
        if not checked.issues:
            st.markdown("No problems found.")
        if len(checked.set_aside):
            st.dataframe(checked.set_aside, hide_index=True, width="stretch")
            ui.download(checked.set_aside, "rows_set_aside.csv", "Download the rows set aside")
    return checked.data


def analyse(data: pd.DataFrame, bundled: bool) -> None:
    c1, c2 = st.columns([1, 2])
    places = sorted(data["location"].unique())
    place = c1.selectbox("Location", places, index=places.index("Mumbai") if "Mumbai" in places else 0)
    if bundled:
        d, current = ui.rainfall_to_date(place)
        d = d.reset_index(drop=True)
    else:
        d = data[data["location"] == place].reset_index(drop=True)
    lo, hi = d["date"].min().date(), d["date"].max().date()
    default = (max(lo, pd.Timestamp(hi.year, 1, 1).date()), hi)
    picked = c2.date_input("Date range", default, min_value=lo, max_value=hi, format="DD/MM/YYYY", key=f"range_{place}_{bundled}")
    if not isinstance(picked, tuple) or len(picked) != 2:
        st.info("Pick an end date to continue.")
        return
    part = d[d["date"].between(pd.Timestamp(picked[0]), pd.Timestamp(picked[1]))].reset_index(drop=True)
    if part["rainfall_mm"].notna().sum() == 0:
        st.warning("There are no rainfall values in this range. Choose different dates.")
        return

    s = analytics.rainfall_summary(part)
    k = st.columns(4)
    k[0].metric("Total rain", f"{s['total']:,.0f} mm")
    k[1].metric("Rainy days", f"{s['rainy_days']:,}", help="Days with 2.5 mm or more, IMD's definition.")
    k[2].metric("Heavy-rain days", s["heavy_days"], help="Days with 64.5 mm or more.")
    k[3].metric("Wettest day", f"{s['max_mm']:.0f} mm", help=f"{s['max_date']:%d %B %Y}")
    if s["missing"]:
        st.caption(f"{s['missing']} day(s) in this range have no value and are left out of the totals.")

    tabs = st.tabs(["Daily", "Monthly", "Year against year", "Heavy spells", "Distribution"])
    with tabs[0]:
        ui.chart(charts.daily_rain(part))
        ui.download(part, "daily_rainfall.csv")
    months = analytics.monthly_table(part)
    with tabs[1]:
        ui.chart(charts.monthly_rain(months))
        st.caption("Part-months at either end of the range cover fewer days. Hover to see how many.")
        st.dataframe(months.rename(columns={"year": "Year", "month": "Month", "total": "Rain (mm)", "days": "Days observed"}), hide_index=True, height=240,
                     column_config={"Year": st.column_config.NumberColumn(format="%d"), "Rain (mm)": st.column_config.NumberColumn(format="%.1f")})
    with tabs[2]:
        years = sorted(d["date"].dt.year.unique(), reverse=True)
        chosen = st.multiselect("Years to compare, up to four", years, default=years[:3], max_selections=4, key=f"years_{place}")
        if chosen:
            ui.chart(charts.cumulative_years(d, sorted(chosen)))
            st.caption("Grey lines are the other years. Uses every year available, not only the date range above.")
        ui.chart(charts.year_heatmap(analytics.monthly_table(d)))
    with tabs[3]:
        normal = d["rainfall_mm"].rolling(3).sum().quantile(0.99)
        level = st.slider("Smallest 3-day total to count, mm", 10, 400, int(min(400, max(10, round(normal / 5) * 5))), 5, key=f"spell_{place}",
                          help="Starts at the level this place exceeds on 1% of days.")
        spells = analytics.heavy_spells(part, level)
        if spells.empty:
            st.info("No spell in this range reaches that total. Lower the slider or widen the dates.")
        else:
            st.dataframe(spells, hide_index=True, width="stretch", column_config={
                "start": st.column_config.DateColumn("Start", format="DD MMM YYYY"), "end": st.column_config.DateColumn("End", format="DD MMM YYYY"),
                "days": "Days", "total_mm": st.column_config.NumberColumn("Total (mm)", format="%.0f"), "peak_day_mm": st.column_config.NumberColumn("Wettest day (mm)", format="%.0f")})
    with tabs[4]:
        ui.chart(charts.distribution(part))
        st.caption("Rainy days only, in IMD's daily intensity classes.")
    if bundled:
        if not current:
            st.caption(f"Recent rainfall could not be fetched, so this ends at {hi:%d %B %Y}.")
        st.caption("Historical reanalysis from the Open-Meteo archive, not a rain gauge and not live. It smooths local cloudbursts, so the true peak on a street is often higher.")


ui.page("Rainfall Analysis", "Look at daily, monthly and yearly rainfall for a city, or check and explore your own file.")
source = st.segmented_control("Data", ["Bundled cities", "Upload a CSV"], default="Bundled cities", label_visibility="collapsed")
frame = upload() if source == "Upload a CSV" else ui.rainfall()
if frame is not None:
    analyse(frame, source != "Upload a CSV")
