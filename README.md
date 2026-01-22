# CFA-Style Early Warning Forecast (Wastewater → Hospital Admissions)

## Overview
This project builds an early-warning forecasting pipeline that uses **CDC NWSS wastewater activity (percentile)** as a leading indicator to predict **next-week adult confirmed COVID hospital admissions** from U.S. hospital reporting data. Outputs include forecasts, state-specific risk alerts, and plain-language narratives for decision support.

## Data Sources (U.S. Government)
- **CDC NWSS Wastewater Metrics** (wastewater signal): `data/ww.csv`
- **U.S. Hospital Reporting / healthdata.gov** (admissions outcome): `data/hosp.csv`

## What This Produces
- `outputs/forecast_results.csv`  
  State-week predictions + errors.
- `outputs/forecast_results_with_alerts_3levels.csv`  
  Adds per-state P75/P90 thresholds + alert level (NORMAL/WATCH/HIGH).
- `outputs/forecast_results_with_narratives.csv`  
  Adds a decision-ready `risk_narrative` column.
- `outputs/summary.txt`  
  Model run summary (rows, MAE, outputs).

## Requirements
- Python 3.10+ (works on macOS)
- Packages: pandas, numpy, scikit-learn

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn

