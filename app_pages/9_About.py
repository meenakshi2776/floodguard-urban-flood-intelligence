import pandas as pd
import streamlit as st

from src import charts, forecasting, risk_prediction, ui
from src.config import APP_NAME, AUTHOR, AUTHOR_URL, DISCLAIMER, REPO_URL

ui.page(f"About {APP_NAME}", "An open project that brings rainfall, flood records and community observations together for Indian cities.")
st.markdown(f"""
Heavy rain and poor drainage flood Indian cities every year, yet it is hard for residents to find out which places have flooded before or how unusual a day's rain is. {APP_NAME} gathers that information in one place for citizens, students, researchers and planners.

{APP_NAME} is created, developed and owned by [{AUTHOR}]({AUTHOR_URL}). The [source code]({REPO_URL}) is open under the MIT licence.
""")
st.warning(DISCLAIMER, icon=":material/warning:")

st.header("How the risk estimate works", anchor=False)
m = risk_prediction.load_metrics()
st.markdown(f"""
1. Each day in each city is marked as an event day if the India Flood Inventory records a flood or damaging heavy rain naming that city's district. Entries longer than ten days are left out, because they do not say which days flooded.
2. Eleven inputs are calculated from rain up to that day, the time of year and the city's past record. Future rain is never used.
3. Several models were compared on 2012–2019, each trained only on earlier years. XGBoost was chosen, in a version where more rain can never lower the estimate. It tied with the best score.
4. It was then tested on 2020–2023, which it had not seen.

Dates in the inventory for 2017 to 2020 had day and month swapped. {APP_NAME} detects and repairs them; without this, those events line up with ordinary dry days.
""")
t = pd.DataFrame(m["validation"]["scores"]).T.sort_values("average_precision", ascending=False).rename(columns={"average_precision": "Average precision", "roc_auc": "ROC-AUC"})
st.dataframe(t.rename_axis("Validation, 2012–2019").reset_index(), hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("Average precision", "ROC-AUC")})
a, b = st.columns(2, gap="large")
with a:
    st.subheader("Final test, 2020–2023", anchor=False)
    x, h = m["test"]["at_moderate"], m["test"]["at_high"]
    st.dataframe(pd.DataFrame({"Measure": ["Accuracy", "Precision", "Recall", "F1"], "Moderate or High": [x[k] for k in ("accuracy", "precision", "recall", "f1")], "High only": [h[k] for k in ("accuracy", "precision", "recall", "f1")]}),
                 hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("Moderate or High", "High only")})
    c = x["confusion"]
    st.dataframe(pd.DataFrame({"": ["Event recorded", "No event recorded"], "Rated Moderate or High": [c["tp"], c["fp"]], "Rated Low": [c["fn"], c["tn"]]}), hide_index=True, width="stretch")
    lo, hi = m["test"]["ci95"]["roc_auc"]
    st.caption(f"ROC-AUC {m['test']['roc_auc']:.3f} (95% interval {lo:.2f} to {hi:.2f}).")
with b:
    st.subheader("What the model relies on", anchor=False)
    imp = pd.DataFrame(m["importance"])
    imp = imp[imp["importance"] > 0].set_index("label")["importance"].round(3)
    ui.chart(charts.ranked_bars(imp, "Loss of skill when shuffled"))

st.header("How the rainfall forecast works", anchor=False)
f = forecasting.load_metrics()
st.markdown(f"Six methods were compared for each city on 2016–2019, and the best was tested on 2020–2025. Across all cities, a plain average for each month has an error of {f['overall_test']['Monthly average (all years)']['mae']:.0f} mm a month, and no method clearly beats it.")

st.header("Data sources", anchor=False)
st.markdown("""
| Data | Provider | Coverage | Licence |
|---|---|---|---|
| Daily rainfall, temperature, humidity | [Open-Meteo historical archive](https://open-meteo.com/en/docs/historical-weather-api), built on ECMWF and Copernicus reanalysis | Ten cities, 2000–2025 (Delhi and Pune from 2010) | CC BY 4.0 |
| Flood events and district indicators | [India Flood Inventory-Impacts v2](https://doi.org/10.5281/zenodo.11069835), IIT Delhi with IMD | India, 1967–2023 | CC BY 4.0 |
| Elevation | Copernicus DEM GLO-90 through Open-Meteo | One point per city and four around it | Copernicus free and open |
| Recent rain and 7-day weather forecast | [Open-Meteo](https://open-meteo.com/) | On request | CC BY 4.0, free for non-commercial use |
| Fallback rainfall | [NASA POWER](https://power.larc.nasa.gov/) | On request | Free and open |
| Place search, routes, map | [OpenStreetMap](https://www.openstreetmap.org/copyright), OSRM | On request | ODbL 1.0 |
""")

st.header("Limits to keep in mind", anchor=False)
st.markdown("""
- Rainfall is a model-based average over an area of roughly 10 to 25 km. Cloudbursts are smoothed out, and other datasets can show twice as much rain for the same day.
- The flood record is incomplete and its reporting has changed over time.
- The model knows nothing about drains, pumps, tides, dams, land use or construction.
- A Low Risk result is not a promise of safety.
""")

st.header("Privacy", anchor=False)
st.markdown("""
FloodGuard has no accounts and does not ask for your name or contact details. It never reads your device location. Files you upload for analysis are processed in memory and not saved. Place searches are sent to Open-Meteo or OpenStreetMap to be answered.

Reports store only what you enter: type, city, place, description, optional position and optional photo. The Report Waterlogging page lists what is public. You can erase a report at any time with its deletion code.
""")
