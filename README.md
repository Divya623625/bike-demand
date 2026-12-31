# Bike Demand Forecasting
Predicts hourly bike rentals using XGBoost.

- Baseline MAE: 80.0
- XGBoost MAE: 45.2 (tested on Oct to Dec 2012)
- FastAPI, Streamlit dashboard, Postgres monitoring with retraining flags
- Limitations: tested with recorded weather; errors rise around holidays

Data: UCI Bike Sharing Dataset (Fanaee-T, 2013), CC BY 4.0