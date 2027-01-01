import pandas as pd
import streamlit as st

from src import analytics, charts, ui

FIRST, LAST = 2010, 2023  # years with both rainfall and flood records for every city

ui.page("Area Comparison", "Put up to four cities side by side. Nothing here is rolled into a score, because the records are too uneven for a ranking to be fair.")
cities, rain, ev = ui.cities(), ui.rainfall(), ui.events()
chosen = st.multiselect("Cities", cities["city"].tolist(), default=["Chennai", "Hyderabad", "Mumbai"], max_selections=4)
if len(chosen) < 2:
    st.info("Choose at least two cities.")
else:
    colors = {c: charts.SERIES[i] for i, c in enumerate(chosen)}
    profiles = [analytics.area_profile(c, rain, ev, cities, FIRST, LAST) for c in chosen]
    st.subheader(f"Facts, {FIRST} to {LAST}", anchor=False)
    rows = {
        "Recorded flood events per year": "events_per_year", "Average yearly rain (mm)": "annual_rain_mm", "Heavy-rain days per year (64.5 mm or more)": "heavy_days_per_year",
        "Wettest day (mm)": "max_day_mm", "Elevation at the city point (m)": "elevation_m", "Slope at the city point (%)": "slope_pct",
        "Share of district ever mapped as flooded (%)": "flooded_area_pct", "Average length of a recorded flood (days)": "mean_flood_duration_days",
    }
    table = pd.DataFrame({p["city"]: {k: f"{p[v]:,.0f}" if v in ("annual_rain_mm", "elevation_m", "max_day_mm", "mean_flood_duration_days") else "under 0.1" if v == "flooded_area_pct" and p[v] < 0.05 else f"{p[v]:,.1f}" for k, v in rows.items()} for p in profiles})
    table.loc["Land use and drainage capacity"] = "Insufficient Data"
    st.table(table)
    st.caption("Elevation is from the Copernicus 90 m model at one point, with slope measured over about 2 km. Flooded share and flood length are district figures from the India Flood Inventory; satellites mostly miss short floods between buildings, so a tiny share does not mean streets stay dry. No open, comparable land-use or drainage dataset was verified for all ten cities, so that row is left empty.")

    st.subheader("Recorded flood events each year", anchor=False)
    ui.chart(charts.small_multiples(analytics.events_per_year(ev, FIRST, LAST).loc[chosen], colors, "events"))
    st.caption("Entries for the same city and dates are counted once. Counts still depend on how fully events were reported. The inventory lists far more events nationally from 2021 onwards, which partly reflects a change in reporting. A low count is not evidence that a city is safe.")

    st.subheader("Rainfall through the year", anchor=False)
    part = rain[rain["location"].isin(chosen) & rain["date"].dt.year.between(FIRST, LAST)]
    monthly = part.groupby(["location", part["date"].dt.month])["rainfall_mm"].sum().unstack(0)[chosen] / (LAST - FIRST + 1)
    ui.chart(charts.lines_by_city(monthly, charts.MONTHS, "Average rain per month (mm)", colors, "%{x}<br>%{y:.0f} mm"))

    st.subheader("Yearly rainfall", anchor=False)
    yearly = part.groupby(["location", part["date"].dt.year])["rainfall_mm"].sum().unstack(0)[chosen]
    ui.chart(charts.lines_by_city(yearly, yearly.index, "Rain per year (mm)", colors, "%{x}<br>%{y:.0f} mm"))

    st.subheader("Things to look into", anchor=False)
    for p, col in zip(profiles, st.columns(len(profiles))):
        col.markdown(f"**{p['city']}**\n" + "".join(f"\n- {t}" for t in analytics.indicators(p)))
        col.caption(f"Rainfall coverage {100 * p['rain_coverage']:.0f}% of days. {p['events']} events on record for {FIRST}–{LAST}.")
    st.caption("These come from fixed rules on the facts above, not from the prediction model.")
    ui.download(table.rename_axis("Indicator").reset_index(), "area_comparison.csv")
