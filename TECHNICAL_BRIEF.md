# Technical Brief: CFA-Style Early Warning Forecast Using Wastewater Signals

## 1) Purpose
This project builds an early-warning forecasting pipeline that uses **wastewater surveillance** as a leading indicator to predict **next-week hospital admissions**. The goal is to support proactive situational awareness by translating upstream outbreak signals into short-horizon healthcare burden forecasts.

## 2) Public Data Sources (U.S. Government)
- **CDC NWSS Wastewater Metrics (wastewater signal):** Percentile-based wastewater activity signal aggregated at the state level.
- **U.S. Hospital Reporting (hospital burden outcome):** Daily hospital admissions aggregated into weekly totals at the state level.

## 3) Modeling Objective
Forecast target:
- **Next-week adult confirmed COVID hospital admissions** at the **state-week** level.

Predictors (features):
- Wastewater signal (state-week mean percentile)
- Current-week admissions
- 1-week lag admissions
- 2-week lag admissions

Forecast horizon:
- **1 week ahead** (t → t+1)

## 4) Data Processing & Integration
Key steps:
1. Ingest raw CSV files for wastewater and hospital reporting.
2. Normalize dates and aggregate both sources to a **weekly** time grain.
3. Resolve interoperability mismatch:
   - Wastewater state names → standardized **2-letter state codes** (e.g., “Texas” → “TX”).
4. Join datasets on **(state, week)** and construct next-week prediction target.

## 5) Methods
Model:
- **Ridge Regression** (interpretable linear model with regularization)

Validation approach:
- **Time-aware split by state** to reduce leakage:
  - First ~80% of time for training
  - Last ~20% of time for testing

Metrics:
- **MAE (Mean Absolute Error)** on held-out test set

## 6) Results (Current Run)
- Joined modeling rows (after lag features): **3,429**
- Held-out test rows: **707**
- Test MAE: **41.90 admissions**

## 7) Decision Support Layer (Risk Alerts)
To support operational interpretation, the forecast outputs are enriched with state-specific alerting:
- **NORMAL:** predicted < state P75 threshold
- **WATCH:** P75 ≤ predicted < P90
- **HIGH:** predicted ≥ P90

A narrative field translates each forecast into plain-language guidance (e.g., “HIGH alert… elevated hospital burden risk.”).

## 8) Outputs
Generated files:
- `outputs/forecast_results.csv`  
  State-week predictions and errors.
- `outputs/forecast_results_with_alerts_3levels.csv`  
  Adds P75/P90 thresholds and alert level.
- `outputs/forecast_results_with_narratives.csv`  
  Adds decision-ready narrative text per row.
- `outputs/summary.txt`  
  Run metadata and evaluation metric(s).

## 9) Limitations
- The model is intentionally simple and interpretable; it does not yet account for:
  - reporting anomalies / backfill
  - changing testing behavior
  - seasonality terms beyond lag structure
  - uncertainty intervals (prediction bands)
- Wastewater coverage varies by location and time; some states/weeks may have reduced representativeness.
- Admissions outcome used is COVID-specific; broader respiratory forecasting would require additional outcome signals.

## 10) Reproducibility
Environment:
- Python (venv), pandas, numpy, scikit-learn

Run order:
1. Generate forecasts: `python run_forecast.py`
2. Add 3-level alerts: `python add_alerts_3levels.py`
3. Add narratives: `python add_narratives.py`

## 11) Next Enhancements (Optional)
- Compare baseline vs wastewater-enhanced model to quantify added signal value.
- Add **2-week ahead** forecasting (t+2).
- Create uncertainty estimates via bootstrapping or quantile regression.
- Publish a simple dashboard (Streamlit) for interactive filtering by state and alert level.

