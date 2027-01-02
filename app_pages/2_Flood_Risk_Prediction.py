import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from src import charts, risk_prediction, ui
from src.config import CITIES, NO_DATA
from src.data_loader import EVENT_RECORD_END
from src.risk_prediction import ModelUnavailable
from src.weather_api import ServiceUnavailable

TRAIN_END = pd.Timestamp("2019-12-31")


def show(row: pd.Series, context: str) -> None:
    """Result card, explanation, and the separate rule-based class."""
    risk = row["risk"]
    if risk == NO_DATA:
        ui.risk_card(NO_DATA, ui.band_meaning(NO_DATA))
        return
    ui.risk_card(risk, f"{context} {ui.band_meaning(risk)}")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("What moved this estimate", anchor=False)
        ui.chart(charts.contributions(risk_prediction.explain(row)))
        st.caption(f"Each bar swaps one group of inputs for what is typical in {row['location']} in that month (season and event record use the ten-city average) and shows how far the estimate moves, in log-odds. These are model sensitivities, not causes.")
    with right:
        st.subheader("The numbers", anchor=False)
        st.dataframe(pd.DataFrame({
            "Input": ["Rain that day", "Rain the day before", "3-day rain", "7-day rain", "30-day rain", "Wet days in a row"],
            "Value": [f"{row['rain_1d']:.1f} mm", f"{row['rain_prev_1d']:.1f} mm", f"{row['rain_3d']:.1f} mm", f"{row['rain_7d']:.1f} mm", f"{row['rain_30d']:.1f} mm", f"{row['wet_spell_days']:.0f}"],
        }), hide_index=True, width="stretch")
        st.markdown(f"**Model score:** {100 * row['probability']:.1f}%")
        b = next(x for x in risk_prediction.load_metrics()["test_bands"] if x["band"] == risk)
        text = f"In testing, {risk} days scored {100 * b['mean_predicted']:.1f}% on average and {100 * b['event_rate']:.1f}% of them had a recorded event."
        st.caption(text + (" Scores this high overstate the chance, so go by the category." if b["mean_predicted"] > 1.5 * b["event_rate"] else ""))
        st.markdown(f"**IMD rain class (a fixed rule, not the model):** {risk_prediction.intensity_class(row['rain_1d'])}")


def past(city: str) -> None:
    d, current = ui.rainfall_to_date(city)
    lo, hi = d["date"].min() + pd.Timedelta(days=30), d["date"].max()
    day = pd.Timestamp(st.date_input("Date", dt.date(2021, 7, 17), min_value=lo.date(), max_value=hi.date(), format="DD/MM/YYYY", width=220))
    if not current:
        st.info(f"Recent rainfall could not be fetched, so dates stop at {hi:%d %B %Y}. Try again later for newer ones.", icon=":material/cloud_off:")
    row = risk_prediction.score_latest(d, day, city)
    show(row, f"Estimate for {city} on {day:%d %B %Y}.")
    e = ui.events()
    near = e[(e["city"] == city) & (e["start"] <= day) & (e["end"] >= day)]
    if day > EVENT_RECORD_END:
        st.info("The flood inventory ends in 2023, so there is no record to compare this date with.", icon=":material/history:")
    elif len(near):
        st.warning("What the record says: " + "; ".join(f"{r.cause or 'event'}, {r.start:%d %b %Y}" + (f" to {r.end:%d %b %Y}" if r.end > r.start else "") for r in near.itertuples()) + ".", icon=":material/history:")
    else:
        st.info("What the record says: no event naming this city on this date. Small floods often go unrecorded.", icon=":material/history:")
    if day <= TRAIN_END:
        st.caption("This date is in the training period, so the model has already learned from it. Pick a date from 2020 onwards for a fair look.")


def latest(city: str) -> None:
    c = CITIES[city]
    try:
        d, source = ui.recent_rain(c.lat, c.lon, ui.today_ist())
    except ServiceUnavailable as exc:
        st.error(f"{exc} Past dates and what-if estimates still work.", icon=":material/cloud_off:")
        return
    d = d.assign(location=city)
    scored = risk_prediction.score_days(d)
    scored["is_forecast"] = scored["date"].map(d.set_index("date")["is_forecast"]).fillna(False).astype(bool)
    ok = scored[scored["risk"] != NO_DATA]
    if ok.empty:
        ui.risk_card(NO_DATA, ui.band_meaning(NO_DATA))
        return
    options = ok.tail(12)["date"].tolist()
    observed = ok[~ok["is_forecast"]]["date"]
    default = options.index(observed.max()) if len(observed) and observed.max() in options else len(options) - 1
    day = st.selectbox("Day", options, index=default, width=320, format_func=lambda x: f"{x:%a %d %b %Y}" + (" (weather forecast)" if x.date() >= ui.today_ist() else ""))
    row = ok[ok["date"] == day].iloc[0]
    kind = "Uses forecast rain, which adds its own error." if row["is_forecast"] else "Uses modelled rain for a day that has passed."
    show(row, f"Estimate for {city} on {day:%d %B %Y}. {kind}")
    st.caption(f"Source: {source}, refreshed at most once an hour. This service mixes weather models that differ from the archive the risk model was trained on, so treat the result as rougher than for past dates.")


def what_if(city: str) -> None:
    st.markdown("Enter rainfall you know or want to test.")
    a, b, c = st.columns(3)
    today = a.number_input("Rain on the day, mm", 0.0, 1000.0, 90.0, 5.0)
    yesterday = a.number_input("Rain the day before, mm", 0.0, 1000.0, 40.0, 5.0)
    before = b.number_input("Rain two days before, mm", 0.0, 1000.0, 10.0, 5.0)
    week = b.number_input("Total for the 4 days before that, mm", 0.0, 2000.0, 30.0, 5.0)
    month = c.number_input("Total for the 23 days before that, mm", 0.0, 5000.0, 150.0, 10.0)
    when = pd.Timestamp(c.date_input("Date", dt.date(ui.today_ist().year, 7, 15), format="DD/MM/YYYY", help="Only the time of year matters."))
    values = np.r_[np.full(23, month / 23), np.full(4, week / 4), before, yesterday, today]
    d = pd.DataFrame({"date": pd.date_range(end=when, periods=30), "location": city, "rainfall_mm": values})
    row = risk_prediction.score_days(d).iloc[-1]
    show(row, f"Estimate for {city} with the rainfall you entered.")
    st.caption("Earlier rain is spread evenly across its days. The model learned from rainfall averaged over a wide area, so a rain-gauge reading will usually look more extreme to it.")


ui.page("Flood Risk Prediction", "Estimate how likely it is that a day’s rain, and the rain before it, leads to a recorded flood event in a city.")
try:
    model = risk_prediction.load_model()
    city = st.selectbox("City", model.cities, index=model.cities.index("Mumbai"), width=320)
    mode = st.segmented_control("What to estimate", ["A past date", "Recent days and forecast", "What if it rains…"], default="A past date") or "A past date"
    {"A past date": past, "Recent days and forecast": latest, "What if it rains…": what_if}[mode](city)
except ModelUnavailable as exc:
    st.error(str(exc), icon=":material/error:")

m = risk_prediction.load_metrics()
with st.expander("How good is this model?"):
    t, mod = m["test"], m["test"]["at_moderate"]
    st.markdown(f"""
The model is {m['model']}, trained on {m['train_days']:,} city-days from 2000–2019 and tested on {m['test_days']:,} later ones, of which only {m['test_event_days']} had a recorded event.

- **It catches most events:** {100 * mod['recall']:.0f}% of event days were rated Moderate or High.
- **It raises many false alarms:** {100 * mod['precision']:.0f}% of the days rated Moderate or High had a recorded event.
- **It is only slightly better than looking at rain alone:** ROC-AUC {t['roc_auc']:.3f}, against {m['test_baselines']['Baseline: rain amount']['roc_auc']:.3f} for ranking days by rainfall. On average precision it is slightly worse ({t['average_precision']:.3f} against {m['test_baselines']['Baseline: rain amount']['average_precision']:.3f}).

Accuracy ({100 * mod['accuracy']:.0f}%) is misleading here: always answering “no flood” would score {100 * (1 - m['base_rate_test']):.0f}%.
""")
    st.dataframe(pd.DataFrame([{"Category": b["band"], "Test days": b["days"], "Days with a recorded event": b["event_days"], "Share with an event": 100 * b["event_rate"]} for b in m["test_bands"]]),
                 hide_index=True, column_config={"Share with an event": st.column_config.NumberColumn(format="%.1f%%")})
with st.expander("What this cannot tell you"):
    st.markdown("""
- It covers a whole city district, not your street. Drains, slopes, pumps, tides and dam releases are not inputs.
- Its target is an event being **recorded**. Small floods are often missed, and reporting varies by city and year.
- It is not a warning service. For warnings, follow [IMD](https://mausam.imd.gov.in/) and [NDMA](https://ndma.gov.in/).
""")
