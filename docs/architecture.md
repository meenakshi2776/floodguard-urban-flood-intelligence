# Architecture

```mermaid
flowchart LR
  subgraph Sources
    IFI[India Flood Inventory v2]
    OMA[Open-Meteo archive]
  end
  subgraph Offline["training/ (run by hand)"]
    BD[build_datasets.py<br>repair dates, match cities]
    TR[train_risk_model.py]
    TF[train_forecasting_model.py]
  end
  subgraph Repo["Files in the repository"]
    D[(data/)]
    M[(models/)]
  end
  subgraph App["Streamlit app"]
    P[app_pages/] --> UI[ui.py, charts.py]
    P --> C[risk_prediction.py, forecasting.py,<br>analytics.py, geospatial.py]
    P --> R[reporting.py, validation.py]
    UI --> W[weather_api.py]
    R --> DB[database.py]
  end
  IFI --> BD
  OMA --> BD
  BD --> D --> TR --> M
  D --> TF --> M
  D --> C
  M --> C
  W <--> EXT[Open-Meteo, NASA POWER,<br>Nominatim, OSRM]
  DB <--> PG[(PostgreSQL,<br>or temporary SQLite)]
```

## Layers

| Layer | Files | Rule |
|---|---|---|
| Pages | `app.py`, `app_pages/` | Layout and wording only |
| Streamlit helpers | `src/ui.py` | The only module in `src/` that imports Streamlit: caching, secrets, shared elements |
| Logic | everything else in `src/` | Plain Python and pandas, tested without a browser |
| Training | `training/` | Writes `data/` and `models/`; never imported by the app |

`app_pages/` is deliberately not called `pages/`. Streamlit treats a `pages/` folder as its older multipage system, and the first visitor after a restart who opens a deep link would get a page without the app's navigation.

## Decisions worth explaining

**One feature function for training and use.** `feature_engineering.rolling_features` serves both, so the model cannot be fed inputs computed differently from those it learned. A test checks that removing future days never changes a feature.

**Missing is not zero.** Gaps in rainfall stay unknown. Any window touching a gap gives no estimate, and the app shows "Insufficient Data".

**Every outside service can fail.** The free quotas are shared with other apps on the same host. `weather_api.py` turns every failure into one exception type, pages catch it, and the bundled data keeps the app useful offline.

**Images live in the database.** Community Cloud's disk is temporary. Keeping the re-encoded photo next to its report means one service to configure and one transaction to save or delete both.

## Database

```mermaid
erDiagram
  incident_categories ||--o{ reports : classifies
  locations ||--o{ reports : "is in"
  report_statuses ||--o{ reports : "current status"
  reports ||--o| report_images : has
  reports ||--o{ report_status_history : logs
  report_statuses ||--o{ report_status_history : records
  reports {
    string report_id PK
    int category_id FK
    int location_id FK
    int status_id FK
    string locality
    text description
    float latitude "optional"
    float longitude "optional"
    bool show_on_map
    datetime submitted_at "UTC"
    string delete_code_hash
  }
  report_images {
    string report_id PK
    string mime
    bytes content
  }
  report_status_history {
    int id PK
    string report_id FK
    int status_id FK
    datetime changed_at "UTC"
    string changed_by
    string note
  }
```

Tables are created on first start. SQL goes through SQLAlchemy Core with bound parameters.

## Security

| Risk | Handling |
|---|---|
| Harmful uploads | Type checked by content, 5 MB and 40-megapixel limits, re-encoded to JPEG. EXIF data, including GPS, and the original name are dropped |
| SQL injection | Bound parameters only |
| Script injection | User text is shown with `st.text`; map popups are HTML-escaped |
| Exposed personal detail | Public lists leave out description and locality. Position needs consent. Photos need the deletion code |
| Deleting others' reports | Ten-character random code, stored as a hash, compared in constant time |
| Moderator access | PBKDF2 hash in secrets, 8 failed attempts per 15 minutes; off when unset |
| Spam | 5 reports per visit, 60 per hour overall. There is no CAPTCHA, so a determined abuser could still fill the hourly limit |
| Leaked credentials | Secrets come from the environment or Streamlit; `.gitignore` excludes them; database errors log only the error type |
