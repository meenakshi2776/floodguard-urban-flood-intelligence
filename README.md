# FloodGuard – Urban Flood Prediction & Community Alert Platform

**Understand Flood Risks. Prepare Better. Protect Communities.**

FloodGuard brings 26 years of daily rainfall, 57 years of recorded flood events and community waterlogging reports together for ten Indian cities. It estimates flood risk for a given day, explains the estimate, and is open about how often it is wrong.

**Live app:** https://floodguard-urban-flood-intelligence.streamlit.app/

![FloodGuard home page showing daily rain during the 2015 Chennai floods](docs/screenshots/home.png)

> FloodGuard is informational. It does not issue official warnings and cannot tell you that a place is safe. In an emergency call 112 and follow IMD, NDMA and local authority instructions.

## The problem

Heavy rain and poor drainage flood Indian cities every year. Yet a resident, student or planner who asks "has this place flooded before?" or "is this much rain unusual here?" has to piece the answer together from scattered sources.

## Objectives

- Make rainfall and flood history easy to explore.
- Estimate risk with a model trained on real recorded events, and test it on years it has not seen.
- Show uncertainty and missing data plainly.
- Let people record what they see, privately by default.

## Features

| Page | What it does |
|---|---|
| Rainfall Analysis | Daily, monthly and yearly views, heavy spells and distribution, for bundled cities or your own CSV. Problem rows are listed with reasons, never dropped silently |
| Flood Risk Prediction | Low, Moderate or High for a past date, recent days and the 7-day forecast, or a what-if. Shows what moved the estimate, and the IMD rain class separately as a rule |
| Interactive Risk Map | City risk, recorded events and consented community reports, filtered by city, category and date |
| Area Comparison | Up to four cities side by side, with no combined score |
| Rainfall Forecasting | The year ahead by month, with ranges and tested errors |
| Location Lookup | Rainfall history for any place in India |
| Route Information | Driving routes with recent community reports beside them. It never calls a route safe |
| Report Waterlogging | Type, place, description, optional photo and position. Gives a report ID and a deletion code |
| Track Reports | Status and history, deletion, and a password-protected moderator view |
| Community Dashboard | Live counts from the database, or clearly labelled demonstration data |

## Screenshots

| | |
|---|---|
| ![Flood risk estimate for Mumbai with contributing factors](docs/screenshots/prediction.png) | ![Mumbai rainfall for 2025](docs/screenshots/rainfall.png) |
| ![Rainfall forecast with an uncertainty range](docs/screenshots/forecast.png) | ![Chennai, Hyderabad and Mumbai compared](docs/screenshots/compare.png) |
| ![Form for reporting waterlogging](docs/screenshots/report.png) | ![Live risk map for 11 July 2022, with Mumbai at High Risk](docs/screenshots/map.png) |

## Architecture

```mermaid
flowchart LR
  IFI[India Flood Inventory v2] --> B[training/<br>clean, label, train, test]
  OM[Open-Meteo archive] --> B
  B --> D[(data/ and models/)]
  D --> L[src/<br>features, model, forecast, maps]
  L --> S[app.py and app_pages/<br>Streamlit]
  S <--> DB[(PostgreSQL, or<br>temporary SQLite)]
  S <--> EXT[Live services: Open-Meteo,<br>NASA POWER, OSRM, OpenStreetMap]
```

Details, the database schema and the reasons behind the main decisions are in [docs/architecture.md](docs/architecture.md).

## Technology

Python 3.11, Streamlit, pandas, NumPy, scikit-learn, XGBoost, statsmodels, GeoPandas, Shapely, PyProj, Folium, Plotly, SQLAlchemy, pytest.

## Project structure

```
app.py                  Entry point and navigation
app_pages/              One file per page
src/
  data_loader.py        Bundled datasets
  preprocessing.py      CSV cleaning with a report of every change
  validation.py         Coordinates, images and text
  feature_engineering.py  Rainfall features, shared by training and the app
  risk_prediction.py    Model loading, scoring, explanations
  forecasting.py        Six monthly methods and the backtest
  geospatial.py         Distances, route buffers, maps
  weather_api.py        Open-Meteo, NASA POWER, Nominatim, OSRM
  database.py           Schema and queries
  reporting.py          Report rules, deletion codes, moderator password
  analytics.py          Summaries behind the charts
  charts.py, ui.py      Plotly figures and Streamlit helpers
training/               Dataset building, training and evaluation
tests/                  94 automated tests
data/, models/          Datasets, trained model, saved metrics
docs/                   Architecture, data sources, model card, limitations
```

## Data

| Data | Source | Coverage | Licence |
|---|---|---|---|
| Daily rainfall | [Open-Meteo historical archive](https://open-meteo.com/en/docs/historical-weather-api) | Ten cities, 2000–2025 (Delhi and Pune from 2010) | CC BY 4.0 |
| Flood events | [India Flood Inventory-Impacts v2](https://doi.org/10.5281/zenodo.11069835), IIT Delhi with IMD | India, 1967–2023 | CC BY 4.0 |
| Elevation | Copernicus DEM GLO-90 through Open-Meteo | City points | Free and open |

### Preprocessing

Three steps matter most:

- **Repairing dates.** The inventory has day and month swapped for 2017–2020. Comparing each event's dates with its stated duration reveals it. On repaired dates, rainfall averages the 91st percentile for the city; on the originals, the 48th, which is no better than picking days at random.
- **Excluding vague events.** Entries longer than ten days are neither positive nor negative examples, because they do not say which days flooded.
- **Keeping gaps as gaps.** Missing rainfall is never treated as zero.

Provenance, checks and limits are in [docs/data_sources.md](docs/data_sources.md).

## Machine learning

### Flood risk

**Target:** the inventory records a flood or damaging heavy-rain event in the city's district that day. **Inputs:** eleven features from rain up to that day, the season and the city's past record.

Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and XGBoost were compared with expanding-window validation inside 2000–2019. XGBoost, constrained so that more rain never lowers the estimate, was tested on 2020–2023.

| Test, 2020–2023 | FloodGuard | Ranking by rain alone |
|---|---|---|
| ROC-AUC | 0.881 | 0.873 |
| Average precision (base rate 0.010) | 0.068 | 0.075 |

| Category | City-days | Had a recorded event |
|---|---|---|
| Low Risk | 11,349 | 0.3% |
| Moderate Risk | 2,393 | 3.5% |
| High Risk | 228 | 8.3% |

At Moderate or above, recall is 0.78, precision 0.04, F1 0.08 and accuracy 0.82. Accuracy means little here, since always answering "no event" scores 0.99.

**In plain words:** the categories separate quiet days from risky ones, and about three in four recorded events are flagged. But most flagged days pass without a recorded event, and the model is no better than a good rainfall index. With this data, rainfall is most of the signal. See the [model card](docs/model_card.md).

### Rainfall forecasting

Six methods were compared per city on 2016–2019 and scored on 2020–2025, one year ahead.

| City | Chosen method | MAE (mm/month) | RMSE | R² | 80% range held |
|---|---|---|---|---|---|
| Ahmedabad | Monthly average | 48 | 95 | 0.61 | 69% |
| Bengaluru | Seasonal ARIMA | 39 | 61 | 0.49 | 81% |
| Chennai | Seasonal ARIMA | 56 | 100 | 0.46 | 72% |
| Delhi | Monthly average | 34 | 55 | 0.60 | 65% |
| Hyderabad | Seasonal ARIMA | 38 | 59 | 0.63 | 68% |
| Jaipur | Seasonal ARIMA | 26 | 45 | 0.68 | 68% |
| Kolkata | Monthly average | 48 | 71 | 0.79 | 74% |
| Lucknow | Seasonal ARIMA | 38 | 61 | 0.72 | 68% |
| Mumbai | Random forest | 79 | 147 | 0.76 | 58% |
| Pune | Seasonal ARIMA | 35 | 62 | 0.74 | 71% |

Across all cities, a plain monthly average has an MAE of 43.6 mm, and no method clearly beats it. The ranges are somewhat too narrow.

## Run it locally

Needs Python 3.11.

```bash
git clone https://github.com/meenakshi2776/floodguard-urban-flood-intelligence.git
cd floodguard-urban-flood-intelligence
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. No keys are needed.

Tests and training:

```bash
pip install -r requirements-dev.txt
pytest
python -m training.train_risk_model
python -m training.train_forecasting_model
```

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub.
2. Choose **Create app**, then pick this repository, branch `main` and main file `app.py`.
3. Under **Advanced settings**, choose Python **3.11**. Add secrets there if you have them.
4. Deploy. No `packages.txt` is needed, because every dependency ships as a wheel.

## Configuration

Both settings are optional. Set them as environment variables, in `.streamlit/secrets.toml` (ignored by Git), or under **Settings > Secrets** on Community Cloud.

| Name | Purpose | If missing |
|---|---|---|
| `DATABASE_URL` | PostgreSQL connection string | Reports go to temporary SQLite, and the app says so |
| `ADMIN_PASSWORD_HASH` | Moderator sign-in | Moderation is switched off |

### Permanent report storage

Community Cloud erases local files when an app restarts, so lasting reports need an outside database. Any PostgreSQL works; [Neon](https://neon.tech) and [Supabase](https://supabase.com) have free plans.

1. Create a project and copy its connection string.
2. Add it to the app's secrets:
   ```toml
   DATABASE_URL = "postgresql://USER:PASSWORD@HOST/DBNAME?sslmode=require"
   ```
3. Reboot the app. Tables are created on first start, and the temporary-storage notice disappears.

### Moderator password

Run `python -m src.reporting`, choose a password, and paste the printed `ADMIN_PASSWORD_HASH` line into the secrets. The password itself is never stored.

## Security and privacy

- Photos are checked by content, limited to 5 MB, and re-encoded without hidden location data.
- Description, street and photo are never public. A position is shown only if the reporter agrees.
- No name, contact detail or device location is collected.
- Reporters can erase a report at any time with their deletion code.
- SQL uses bound parameters. No secrets are in the repository.

More in [docs/architecture.md](docs/architecture.md#security).

## Limitations

- Rainfall is a modelled area average and misses street-level cloudbursts.
- The flood record is incomplete, covers whole districts and ends in 2023.
- Drains, tides, dams and land use are not represented.
- Free weather services share their quota between apps, so live features can pause. Bundled data keeps working.

Full list in [docs/limitations.md](docs/limitations.md).

## Future improvements

- Train on IMD gauge or 0.25° gridded rainfall and compare.
- Add hourly rain intensity, which matters more for streets than daily totals.
- Add verified ward-level waterlogging points where cities publish them.
- Recalibrate the High category once more recent events are available.
- Add a CAPTCHA and photo moderation queue if reporting grows.

## Author

**Meenakshi Singanamala**, project owner, author and developer
GitHub: https://github.com/meenakshi2776

Code is under the [MIT licence](LICENSE). Data keeps its original licences.
