# Data sources

Accessed 1 January 2027. Nothing here is live unless it says so.

## 1. Daily rainfall (`data/rainfall_daily.csv.gz`)

| | |
|---|---|
| Dataset | Open-Meteo Historical Weather API, daily `precipitation_sum`, `temperature_2m_mean`, `relative_humidity_2m_mean` |
| Provider | Open-Meteo, from ECMWF IFS and Copernicus ERA5/ERA5-Land reanalysis |
| URL | https://open-meteo.com/en/docs/historical-weather-api |
| Places | One point in each of ten cities (coordinates in `data/cities.csv`) |
| Time | 2000-01-01 to 2025-12-31; Delhi and Pune from 2010-01-01. Temperature and humidity from 2010 |
| Units | mm per day, °C, % |
| Licence | CC BY 4.0, https://open-meteo.com/en/licence |
| Size | 87,664 city-days, no gaps |

**How it was obtained.** The bundled file combines two public copies of Open-Meteo downloads: [Weather-Prediction-Using-Big-Data-Analysis](https://github.com/sanketkulkarni87/Weather-Prediction-Using-Big-Data-Analysis) (2010–2025) and [weather-analytics-system](https://github.com/Akanksha2007/weather-analytics-system) (2000–2024). Only the Open-Meteo data was used, no code. Checks made:

- For eight cities, the two copies match on all 5,479 overlapping days, so the second was used to reach back to 2000.
- Delhi and Pune differ between the copies because different coordinates were sampled, so they start in 2010.
- Five days for Mumbai (1–5 July 2019) were compared with the live API and match exactly. `tests/test_data_loader.py` keeps that check.

To download everything from Open-Meteo directly, run `training/build_datasets.py` without the `--rainfall` options.

**Limitations.** This is model-based rainfall averaged over a grid cell of roughly 10 to 25 km, not a rain gauge. It smooths cloudbursts. Products also disagree: for 1 July 2019 in Mumbai, Open-Meteo gives 36.6 mm and NASA POWER 94.4 mm.

## 2. Flood events (`data/flood_events.csv`) and district indicators

| | |
|---|---|
| Dataset | India Flood Inventory-Impacts (IFI-Impacts), version 2 |
| Provider | HydroSense Lab, IIT Delhi, with the India Meteorological Department |
| URL | https://doi.org/10.5281/zenodo.11069835 (mirror: https://github.com/msaharia/India-flood-inventory-impacts) |
| Places | India, by district |
| Time | 1967 to 2023 |
| Variables | Start and end dates, cause, districts, state; flooded area (%), population, mean flood duration |
| Licence | CC BY 4.0 for version 2. **Version 4 is CC BY-NC 4.0 and is not used here** |
| Checksum | `IndiaFloodInventory.csv`, MD5 `233f0bcdbf79dacc0ed572931be17892`, as published on Zenodo |
| Citation | Saharia, M., Jain, A., Baishya, R.R. et al. (2021). India flood inventory. *Natural Hazards* 108, 619–633. https://doi.org/10.1007/s11069-021-04698-6 |

**Preprocessing** (`training/build_datasets.py`):

1. *Date repair.* For 2017–2020, day and month are swapped wherever both are 12 or less. Evidence: for multi-day events in those years, the stated duration matches the dates as written in 0–8% of cases, and in 90–100% after swapping. Every other year since 1995 shows the reverse. An independent check agrees: on repaired dates, city rainfall sits at the 91st percentile on average; on the original dates, at the 48th.
2. *City matching.* Entries naming a city's district are kept. "Bengaluru Rural" is included with Bengaluru, and every Delhi district with Delhi.
3. *Cause filter.* Entries whose only cause is a landslide are removed.
4. *Merging.* Entries for a city with identical dates become one event. 804 events remain.
5. *Precision flag.* Events longer than ten days are usually whole-month or whole-season summaries. They are counted as events but are neither positive nor negative examples for the model.

**Limitations.** The source has no coordinates, so events are placed at the city, never at an invented point. Reporting is incomplete and changed over time: 153 entries nationally in 2020, 1,138 in 2022. Flooded area comes from satellites, which mostly miss short floods between buildings.

## 3. Elevation (in `data/cities.csv`)

| | |
|---|---|
| Dataset | Copernicus DEM GLO-90 |
| Provider | ESA/Copernicus, served by Open-Meteo |
| URL | https://open-meteo.com/en/docs/elevation-api |
| Variables | Elevation in metres at the city point and 0.01° north, south, east and west; slope derived over about 2 km |
| Licence | Free and open under the Copernicus DEM licence, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA |
| Limitations | One point cannot describe a city. It is a surface model, so buildings and trees raise it |

Elevation and slope are shown in Area Comparison but are **not** model inputs. With ten cities, a value fixed per city would only act as a city label.

## 4. Services used while the app runs

| Service | Used for | Terms | Limits |
|---|---|---|---|
| [Open-Meteo](https://open-meteo.com/en/terms) archive, forecast, geocoding | Rainfall since 1 January 2026, recent days, 7-day forecast, place search | CC BY 4.0; free API for non-commercial use | Under 10,000 calls a day, 5,000 an hour and 600 a minute **per server address**, which hosted apps share. Results are cached for 1 to 24 hours |
| [NASA POWER](https://power.larc.nasa.gov/) | Fallback rainfall history in Location Lookup | Free and open | Lags by a few days. Never fed to the risk model |
| [Nominatim](https://operations.osmfoundation.org/policies/nominatim/) | Fallback place search | ODbL 1.0 | Light use only; results cached for a week |
| [OSRM demo server](https://project-osrm.org/) | Driving routes | ODbL 1.0 data | No uptime promise; ignores traffic and flooding |
| [OpenStreetMap tiles](https://www.openstreetmap.org/copyright) | Base map | ODbL 1.0 | Light use only |

## 5. Demonstration reports (`data/sample_reports.csv`)

120 random combinations of type, city, status and date, written by `training/make_sample_reports.py`. **They describe no real incident**, have no coordinates, and are labelled as demonstration data wherever they appear.

## 6. Considered and not used

| Source | Reason |
|---|---|
| NASA GPM IMERG | Needs an Earthdata login and large downloads for what would be ten points |
| IMD gridded rainfall (0.25°) | Good candidate. Yearly files need a separate download and conversion, and no live service matches them for recent days |
| Land use, drainage networks | No open, comparable dataset was verified for all ten cities, so the app shows "Insufficient Data" |
| Kaggle "flood risk India" tables | Circulating copies are synthetic |

## 7. Fonts

IBM Plex Sans and IBM Plex Sans Condensed, © IBM Corp., SIL Open Font License 1.1 (`static/IBM-Plex-OFL.txt`).
