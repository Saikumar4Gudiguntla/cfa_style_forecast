# CFA-Style Early Warning Forecast — Wastewater Signals to Predict Next-Week Hospital Admissions

**One-line value:** Uses wastewater surveillance signals to forecast near-term hospital admission risk and support early operational decision-making.  
**Domain:** Healthcare Analytics / Public Health Informatics / Forecasting  
**Status:** MVP ✅ Reproducible Batch Forecasting Pipeline

---

## Why this exists (Impact)

Healthcare systems often react too late to admission surges because hospital data is a lagging indicator.

This project explores whether wastewater surveillance — an earlier signal of community spread — can be translated into a practical early-warning forecast.

Who benefits:
- Public health analysts
- Hospital operations teams
- Health informatics engineers

Measurable outcome:
- 707 out-of-sample forecasts
- 41.90 MAE using interpretable Ridge regression
- State-level risk alerts (NORMAL / WATCH / HIGH)

---

## What it does

- ✅ Integrates CDC NWSS wastewater metrics with U.S. hospital admission data
- ✅ Engineers weekly time-series features and lag variables
- ✅ Builds leakage-aware forecasting pipeline
- ✅ Generates next-week admission predictions
- ✅ Produces decision-support alerts using percentile thresholds
- ✅ Outputs audit-ready forecast tables and narratives

---

## Architecture (High Level)

Public Datasets → Cleaning & Standardization → Weekly Aggregation  
→ Feature Engineering (lags + next-week target)  
→ Ridge Regression Model → Forecast Outputs → Risk Alert Classification

This is a reproducible **batch-based forecasting pipeline**, validated using historical data but designed for potential weekly scheduling in production environments.

---

## Tech Stack

- Python (pandas, NumPy)
- scikit-learn (Ridge Regression)
- Git/GitHub
- macOS CLI

---

## Key Design Decisions

- Chose **Ridge Regression** for interpretability and stability
- Used **time-aware splitting** to avoid leakage
- Built percentile-based alerting (P75 / P90) to make results understandable for non-technical stakeholders

---

## Outputs

- Forecast results table (state-week level)
- Risk alert classification (NORMAL / WATCH / HIGH)
- Narrative decision-support field
- Reproducible run summary

---

## What this project is NOT

- Not real-time streaming
- Not always-on production infrastructure

This is a **reproducible analytical prototype** focused on correctness, explainability, and healthcare decision readiness.

---

## Future Improvements

- Scheduled orchestration (cron/Airflow)
- Dashboard visualization
- Multi-signal modeling (mobility, vaccination, syndromic data)

---

## Author Perspective

Built as a health informatics forecasting prototype demonstrating how early surveillance signals can be converted into operational intelligence.
