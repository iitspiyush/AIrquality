# 🌫️ India Air Quality Dashboard

An interactive analytics dashboard that turns the Central Pollution Control Board's (CPCB) real-time station feed into India's **official National Air Quality Index** for every monitoring station. It combines mapping, state and city rankings, pollutant statistics and two machine-learning experiments.

![Dashboard header, headline figures and station map](docs/screenshots/hero.png)

**Python · Streamlit · Plotly · pandas · scikit-learn · pytest**

## Highlights

- **Official AQI, not an approximation.** Each station's AQI is computed with CPCB's rules: the highest pollutant sub-index sets the AQI and names the *prominent pollutant*. A station is valid only if it reports at least 3 pollutants including PM2.5 or PM10.
- **466 stations on a live map**, coloured by the six CPCB categories (Good → Severe).
- **Auto-generated key findings** that update with the filters.
- **State and city rankings**, plus a treemap of monitoring coverage.
- **Pollutant analysis:** distributions, how often each pollutant breaks the Satisfactory limit, and correlations across stations.
- **Station explorer:** an AQI gauge, CPCB health advisory and pollutant breakdown (min / avg / max) for any station.
- **Machine learning, evaluated honestly:**
  - estimating PM2.5 where it isn't measured, with 5-fold cross-validation against a no-skill baseline;
  - K-Means clustering of stations by pollution fingerprint, visualised with PCA.
- **Tested** AQI logic (17 unit tests) and downloadable CSV outputs.

## Screenshots

| Overview | States & cities |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![States and cities](docs/screenshots/states_rank.png) |
| **Pollutants** | **Station explorer** |
| ![Pollutants](docs/screenshots/pollutants.png) | ![Station explorer](docs/screenshots/station.png) |
| **ML: PM2.5 estimation** | **ML: station clustering** |
| ![PM2.5 model](docs/screenshots/ml_pm25.png) | ![Clustering](docs/screenshots/ml.png) |

## Getting started

```bash
pip install -r requirements.txt
streamlit run air_quality_dashboard.py
```

The app opens at http://localhost:8501. To run the tests:

```bash
pip install pytest
pytest
```

## Project structure

```
├── air_quality_dashboard.py   # Streamlit UI: layout, filters, charts (7 tabs)
├── aqi.py                     # CPCB AQI rules: categories, station AQI, validity
├── models.py                  # ML: PM2.5 estimation (CV) and K-Means clustering
├── tests/test_aqi.py          # Unit tests for the AQI logic
├── air_quality_data.csv       # CPCB snapshot (12 Apr 2025, 16:00 IST)
├── .streamlit/config.toml     # Theme
└── docs/screenshots/          # Images used in this README
```

## Methodology

**Data.** CPCB real-time air quality feed from data.gov.in: 2,544 rows (one per station and pollutant) from 478 stations in 251 cities across 31 states and UTs. Each row gives the min, max and average **sub-index** on the National AQI scale for one of PM2.5, PM10, NO2, SO2, CO, OZONE and NH3. During loading, state names are cleaned (e.g. `Andhra_Pradesh` → `Andhra Pradesh`) and timestamps are parsed day-first. If the file holds several timestamps, each station's latest one is used.

**AQI.** Station AQI = max(sub-indices). The categories are CPCB's:

| Category | AQI | Health impact |
|---|---|---|
| Good | 0–50 | Minimal impact |
| Satisfactory | 51–100 | Minor breathing discomfort for sensitive people |
| Moderate | 101–200 | Discomfort for people with lung or heart disease, children and older adults |
| Poor | 201–300 | Breathing discomfort for most people on prolonged exposure |
| Very Poor | 301–400 | Respiratory illness on prolonged exposure |
| Severe | 401–500 | Affects healthy people; serious for those with existing diseases |

**PM2.5 estimation.** Features are the other six pollutant sub-indices plus latitude and longitude; missing values are filled with the median. Three models (mean-only baseline, linear regression, random forest) are compared with 5-fold cross-validation, so every score comes from unseen stations.

**Clustering.** Pollutant profiles are standardised, then grouped with K-Means (k = 4). PCA reduces them to 2-D for plotting, and each cluster is named after the pollutants that stand out in it.

## Key results (12 Apr 2025 snapshot)

- **76%** of valid stations had *Good* or *Satisfactory* air; the median station AQI was **70**.
- **PM10** was the prominent pollutant at **57%** of stations.
- **14 stations** were *Poor* or worse. The worst was Mandir Marg, Delhi (AQI 317, ozone-driven).
- PM2.5 can be estimated from other pollutants with a cross-validated **R² of 0.34**, cutting the error by **17%** against the baseline. PM10 is by far the strongest predictor.
- Four distinct station groups appear, including **21 ozone-dominated stations**, 14 of them in Delhi.

## Limitations and next steps

- The dataset is a single snapshot, so there is no time-series analysis. Collecting hourly snapshots from the data.gov.in API would enable trends and forecasting.
- The PM2.5 estimator is a rough guide (R² ≈ 0.34), not a substitute for sensors. Adding weather data (wind, humidity) would likely improve it.

## Credits

Data: Central Pollution Control Board, Government of India, via data.gov.in. The project report and slides are in the repository root.
