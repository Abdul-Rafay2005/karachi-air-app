# Karachi Air Pollution & Disease Risk Prediction System

Streamlit app + scikit-learn / XGBoost pollutant forecasting + literature-based relative disease risk.

## IMPORTANT: what this project can and cannot do
- The Karachi files contain **no health data**. `pollutant_disease_links.xlsx` holds *literature associations* (26 rows: pollutant, disease, direction, effect size) from studies in other countries, mostly older adults.
- Pollution and disease records therefore **cannot be matched by location and date**, and **no disease-case model can be trained**. The app shows "Estimated cases: Not available" and never invents numbers.
- What is real ML: **daily pollutant forecasts** (Random Forest + XGBoost) trained on your OpenWeatherMap data.
- Disease output is a **relative exposure-risk index** (Low/Moderate/High), not a probability of illness. Hazard ratios given "per interquartile range" are not converted (study IQRs are not in the document). A relative risk per 10 µg/m³ is shown only for PM2.5→Alzheimer's, PM2.5→Parkinson's, PM10→vascular dementia. CO effects are in ppm in studies vs µg/m³ here, so they are not applied.
- No hourly disease risk is claimed. The hour selector only rescales pollutant levels by a typical hour-of-day shape.

## Data findings
- 11 hourly `.xlsx` files, 2021-01-01 to 2026-09-30, PM2.5, PM10, CO, NO2, SO2, O3 (µg/m³); modelled data, not station readings.
- The 11 files hold only **5 distinct datasets** (G1–G5; locations in a group are identical).
- ~1,128 missing hours per file (kept as gaps), a few `-9999` codes set to missing, days with <18 hourly readings left blank. Nothing is imputed. Extreme spikes are kept as delivered.
- **Structural break from mid-2025:** CO roughly halves, NO2 and SO2 collapse to near zero (NO2 ≈ 0.1 µg/m³ in recent months vs ~30 before), PM2.5 halves. Winter 2025-26 is far cleaner than earlier winters. Cause unknown, probably a change in the modelled source. Forecasts follow the recent level, so NO2/SO2 can look "Low". Validate against ground stations.

## Method
- Daily means per area group. Direct multi-horizon forecasting (1-120 days after the last observed day, 2026-09-29): one RF and one XGBoost model per pollutant, using that pollutant's last/7/30/90-day means, horizon, season, and area group.
- Evaluation: expanding-window time backtest (3 folds, no future data in training), vs. two baselines (monthly average, last-7-day mean). Chosen model per pollutant = lowest pooled RMSE of RF/XGB. Saved models are refit on all data.
- 80% error ranges in the app come from backtest residuals by horizon.
- Risk: pollutant levels are ranked against all Karachi days 2021-2026; each disease score is a weighted mean rank of its positively linked pollutants (weights = supporting study rows in the Excel); Low/Moderate/High = historical terciles.

## Backtest results (pooled, daily mean, µg/m³)
| Pollutant | Model used | MAE | RMSE | R² | Monthly-avg MAE | Last-7d MAE |
|---|---|---|---|---|---|---|
| PM2.5 | XGBoost | 27.6 | 41.1 | 0.26 | 31.0 | 29.2 |
| PM10 | XGBoost | 51.2 | 69.4 | -0.06 | 58.8 | 52.7 |
| CO | XGBoost | 536.7 | 750.1 | 0.03 | 552.4 | 361.7 |
| NO2 | Random Forest | 16.5 | 22.9 | -0.08 | 16.9 | 10.3 |
| SO2 | Random Forest | 6.3 | 8.5 | 0.20 | 6.9 | 4.7 |
| O3 | XGBoost | 16.9 | 23.8 | 0.44 | 17.1 | 20.3 |

Honest reading: skill is **modest**. The models beat the monthly average slightly, but for CO, NO2 and SO2 the simple last-7-day mean has lower error in the backtest because of the 2025 break. Negative R² means worse than predicting the test mean. See the app's "Model evaluation" tab for per-fold and per-horizon results. Risk-category agreement (predicted vs actual exposure, within one category) is 91-95%; this measures exposure forecasting only, not disease accuracy.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Trained models and processed data are included, so this is enough. To rebuild from raw data, put the 11 `karachi_*_openweather_*.xlsx` files (or the zip) in `data/raw/`, then:
```bash
python src/data_prep.py   # clean, group, daily aggregation
python src/train.py       # backtest + train + save models (~5-10 min)
```

## Files
`app.py` Streamlit UI · `src/data_prep.py` · `src/forecast.py` features/prediction · `src/train.py` · `src/risk.py` · `models/*.joblib` · `reports/` metrics, calibration, data quality, training log · `data/processed/` daily table, hourly profile, location groups.

XGBoost models are stored in XGBoost's native JSON format (portable across versions). Random Forest models are joblib files and need the scikit-learn version in requirements.txt. If loading ever fails, run `python src/train.py` to rebuild all models on your machine (~5 min).
