import pandas as pd
import streamlit as st

from src import charts, forecasting, ui
from src.forecasting import NotEnoughHistory
from src.preprocessing import clean_rainfall, read_csv
from src.validation import ValidationError


@st.cache_data(show_spinner="Fitting and back-testing the forecast", max_entries=60)
def run(daily: pd.DataFrame, horizon: int, method: str | None):
    return forecasting.make_forecast(forecasting.monthly_totals(daily), horizon, method)


def trend_only(daily: pd.DataFrame, reason: str) -> None:
    st.warning(f"{reason} Here is what the history shows instead.", icon=":material/show_chart:")
    y = forecasting.monthly_totals(daily).dropna()
    if len(y):
        ui.chart(charts.columns(y.index, y, "Rain per month (mm)", "%{x|%b %Y}<br>%{y:.0f} mm"))


def show(daily: pd.DataFrame, method: str | None, city: str | None) -> None:
    horizon = st.slider("Months ahead", 3, 12, 12, width=320)
    try:
        f = run(daily, horizon, method)
    except NotEnoughHistory as exc:
        trend_only(daily, str(exc))
        return
    ui.chart(charts.forecast(f.history, f.table))
    st.caption(f"Forecast for {f.table['month'].iloc[0]:%B %Y} to {f.table['month'].iloc[-1]:%B %Y}, made from data up to {f.history.index[-1]:%B %Y}. "
               "This is rainfall, not flooding: a dry month can still bring one damaging cloudburst.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Forecast table", anchor=False)
        st.dataframe(f.table, hide_index=True, width="stretch", column_config={
            "month": st.column_config.DateColumn("Month", format="MMM YYYY"), "forecast": st.column_config.NumberColumn("Forecast (mm)", format="%.0f"),
            "low": st.column_config.NumberColumn("Range from (mm)", format="%.0f"), "high": st.column_config.NumberColumn("to (mm)", format="%.0f")})
        ui.download(f.table, "rainfall_forecast.csv")
    with right:
        st.subheader("How far off it usually is", anchor=False)
        st.markdown(f"**Method:** {f.method}")
        if city:
            m = forecasting.load_metrics()["cities"][city]
            t = m["test"]
            st.markdown(f"""
Tested on 2020–2025, one year ahead at a time:

- **Average error (MAE):** {t['mae']:.0f} mm a month
- **RMSE:** {t['rmse']:.0f} mm
- **R²:** {t['r2']:.2f}, most of which is the ordinary seasonal cycle
- **Range:** meant to hold 80% of months; it held {100 * m['interval_coverage']:.0f}% in testing
""")
        else:
            s = f.scores
            r2 = f"{s['r2']:.2f}" if s["r2"] is not None else "not defined"
            st.markdown(f"Back-tested on your data one year at a time, choosing the best of {len(forecasting.QUICK_METHODS)} methods: average error **{s['mae']:.0f} mm** a month, RMSE {s['rmse']:.0f} mm, R² {r2}. The same years were used to choose the method, so expect slightly larger errors.")
    if city:
        with st.expander("All methods compared"):
            m = forecasting.load_metrics()
            one = m["cities"][city]
            st.dataframe(pd.DataFrame([{"Method": k, f"{city}: 2016–2019 MAE (used to choose)": one["validation_mae"][k], f"{city}: 2020–2025 MAE": v["mae"], "All cities: 2020–2025 MAE": m["overall_test"][k]["mae"]}
                                       for k, v in one["test_all_methods"].items()]), hide_index=True, width="stretch")
            st.caption("Across all ten cities, no method clearly beats the plain average for each month. Rainfall months ahead is mostly the seasonal pattern plus chance.")


ui.page("Rainfall Forecasting", "Monthly rainfall for the year ahead, with a range that shows how uncertain it is.")
source = st.segmented_control("Data", ["Bundled cities", "Upload a CSV"], default="Bundled cities", label_visibility="collapsed")
if source == "Upload a CSV":
    file = st.file_uploader("Daily rainfall CSV with at least six years of data", type=["csv"])
    if file:
        try:
            checked = clean_rainfall(read_csv(file.getvalue())).data
            place = st.selectbox("Location", sorted(checked["location"].unique()), width=320)
            show(checked.loc[checked["location"] == place, ["date", "rainfall_mm"]], None, None)
        except ValidationError as exc:
            st.error(str(exc))
    else:
        st.info("Choose a file with a date column and a rainfall column in mm.")
else:
    table = forecasting.load_metrics()["cities"]
    city = st.selectbox("City", sorted(table), index=sorted(table).index("Mumbai"), width=320)
    rain, current = ui.rainfall_to_date(city)
    if not current:
        st.info(f"Recent rainfall could not be fetched, so the forecast starts after the bundled data ends ({rain['date'].max():%B %Y}). Some of these months have already passed.", icon=":material/cloud_off:")
    show(rain[["date", "rainfall_mm"]], table[city]["method"], city)
