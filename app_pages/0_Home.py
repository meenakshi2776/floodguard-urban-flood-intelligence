import pandas as pd
import streamlit as st

from src import charts, risk_prediction, ui
from src.config import APP_NAME, HEAVY_MM, TAGLINE

STORMS = {
    "Chennai, November and December 2015": ("Chennai", "2015-10-25", "2015-12-20"),
    "Mumbai, June to August 2005": ("Mumbai", "2005-06-15", "2005-08-15"),
    "Hyderabad, October 2020": ("Hyderabad", "2020-09-20", "2020-10-31"),
    "Bengaluru, August to October 2017": ("Bengaluru", "2017-08-01", "2017-10-31"),
}

ui.page(APP_NAME, f"{TAGLINE} Explore 26 years of daily rainfall and the recorded flood history of ten Indian cities, and add what you see on your own street.")

name = st.selectbox("See what a flood season looks like", list(STORMS), width=420)
city, start, end = STORMS[name]
rain, ev = ui.rainfall(), ui.events()
d = rain[(rain["location"] == city) & rain["date"].between(start, end)].reset_index(drop=True)
e = ev[(ev["city"] == city) & (ev["end"] >= start) & (ev["start"] <= end)]
marked = pd.Series(False, index=d.index)
for r in e[e["day_precise"]].itertuples():
    marked |= d["date"].between(r.start, r.end)
ui.chart(charts.daily_rain(d, marked, hanging=True, height=360))
peak = d.loc[d["rainfall_mm"].idxmax()]
note = (f"Rain hangs from the top, the way hydrologists plot it. The wettest day was {peak['date']:%d %B %Y}, with {peak['rainfall_mm']:.0f} mm. "
        f"Orange marks {int(marked.sum())} days on which the India Flood Inventory records an event naming {city}.")
vague = e[~e["day_precise"]]
if len(vague):
    note += f" {len(vague)} longer entry for this period is not marked, because it does not say which days flooded." if len(vague) == 1 else f" {len(vague)} longer entries for this period are not marked, because they do not say which days flooded."
st.caption(note + " This rainfall is an average over an area about 10 km across or more, so street-level cloudbursts were heavier.")

st.header("Where to start", anchor=False)
a, b = st.columns(2, gap="large")
with a:
    st.subheader("Understand the risk", anchor=False)
    st.page_link("app_pages/2_Flood_Risk_Prediction.py", label="Estimate flood risk for a city and day", icon=":material/flood:")
    st.page_link("app_pages/3_Interactive_Risk_Map.py", label="See all ten cities on the map", icon=":material/map:")
    st.page_link("app_pages/1_Rainfall_Analysis.py", label="Analyse rainfall, or upload your own CSV", icon=":material/rainy:")
    st.page_link("app_pages/6_Area_Comparison.py", label="Compare cities side by side", icon=":material/compare:")
    st.page_link("app_pages/7_Rainfall_Forecasting.py", label="Look at the year ahead", icon=":material/show_chart:")
with b:
    st.subheader("Help your neighbourhood", anchor=False)
    st.page_link("app_pages/4_Report_Waterlogging.py", label="Report waterlogging or a blocked drain", icon=":material/add_a_photo:")
    st.page_link("app_pages/5_Track_Reports.py", label="Check or delete a report you made", icon=":material/fact_check:")
    st.page_link("app_pages/8_Community_Dashboard.py", label="See what people are reporting", icon=":material/monitoring:")
    st.page_link("app_pages/10_Location_Lookup.py", label="Look up rainfall for any place in India", icon=":material/search:")
    st.page_link("app_pages/11_Route_Information.py", label="Check reports along a route", icon=":material/route:")

st.header("What is behind it", anchor=False)
m = risk_prediction.load_metrics()
st.markdown(
    f"""
- **Rainfall:** {len(rain):,} daily records for {rain['location'].nunique()} cities, {rain['date'].min():%Y} to {rain['date'].max():%Y}, of which {(rain['rainfall_mm'] >= HEAVY_MM).sum()} reach IMD's heavy-rain level.
- **Flood history:** {len(ev)} recorded events from 1967 to 2023, compiled by IIT Delhi from India Meteorological Department reports.
- **Risk model:** {m['model'].split(' (')[0]}, trained on 2000–2019 and tested on 2020–2023. It separates quiet days from risky ones fairly well (ROC-AUC {m['test']['roc_auc']:.2f}), but most days it flags pass without a recorded flood.
"""
)
st.page_link("app_pages/9_About.py", label="Read how it works and where it falls short", icon=":material/info:")
