import pandas as pd
import streamlit as st

from src import analytics, charts, data_loader, database, ui
from src.config import REPORT_STATUSES

ui.page("Community Dashboard", "What people have reported through FloodGuard, next to the historical flood record.")
live = database.list_reports(ui.engine())
source = st.segmented_control("Reports to show", ["Community reports", "Demonstration data"], default="Community reports" if len(live) else "Demonstration data")
demo = source == "Demonstration data"
if demo:
    df = data_loader.load_sample_reports()
    st.warning("Demonstration data: these 120 reports are randomly generated to show how the dashboard works. They describe no real incident.", icon=":material/science:")
else:
    df = live.assign(submitted_at=live["submitted_at"] + pd.Timedelta(hours=5, minutes=30))
    ui.storage_notice()

if df.empty:
    st.info("No community reports yet. Choose Demonstration data to see the dashboard filled in.")
    st.page_link("app_pages/4_Report_Waterlogging.py", label="Report waterlogging", icon=":material/add_a_photo:")
else:
    label = " (demo)" if demo else ""
    m = analytics.report_metrics(df)
    k = st.columns(4)
    k[0].metric(f"Total reports{label}", m["total"])
    k[1].metric(f"Unresolved{label}", m["open"], help="Submitted, Under Review or Verified.")
    k[2].metric(f"Resolved{label}", m["resolved"])
    k[3].metric(f"High-concern{label}", m["high_concern"], help="Unresolved reports of street flooding or of a river or lake overflowing.")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("By incident type", anchor=False)
        ui.chart(charts.ranked_bars(df["category"].value_counts(), "Reports"))
        st.subheader("By status", anchor=False)
        s = df["status"].value_counts().reindex(REPORT_STATUSES, fill_value=0)
        ui.chart(charts.columns(s.index, s, "Reports", "%{x}<br>%{y} reports"))
    with b:
        st.subheader("By city", anchor=False)
        ui.chart(charts.ranked_bars(df["city"].value_counts(), "Reports"))
    st.subheader("By month", anchor=False)
    t = analytics.monthly_reports(df)
    ui.chart(charts.columns(t["month"], t["reports"], "Reports", "%{x|%B %Y}<br>%{y} reports"))

st.header("Historical flood events", anchor=False)
ev = ui.events()
unique = ev.drop_duplicates(["city", "event_id"])
st.markdown(f"The India Flood Inventory holds **{len(unique)}** city event records for 1967 to 2023. These come from India Meteorological Department reports and are separate from the community reports above.")
a, b = st.columns(2, gap="large")
with a:
    st.subheader("By city", anchor=False)
    ui.chart(charts.ranked_bars(unique["city"].value_counts(), "Recorded events"))
with b:
    st.subheader("By month of the year", anchor=False)
    s = unique["start"].dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    ui.chart(charts.columns(charts.MONTHS, s, "Recorded events", "%{x}<br>%{y} events"))
with st.expander("Browse the event records"):
    city = st.selectbox("City", sorted(ev["city"].unique()), width=320)
    st.dataframe(ev[ev["city"] == city].sort_values("start", ascending=False)[["start", "end", "cause", "districts", "date_repaired", "event_id"]], hide_index=True, width="stretch",
                 column_config={"start": st.column_config.DateColumn("Start", format="DD MMM YYYY"), "end": st.column_config.DateColumn("End", format="DD MMM YYYY"), "cause": "Cause as recorded",
                                "districts": "Districts named", "date_repaired": st.column_config.CheckboxColumn("Date repaired", help="Day and month were swapped in the source and have been corrected."), "event_id": "Source ID"})
