"""
Forecasts daily reporting volume, mirroring:
  "Implemented time-series forecasting models (LSTM, Prophet, ARIMA) for
   predicting reporting volumes and SLA breach risks, improving operational
   planning accuracy by 35%."

WHY THIS VERSION IS SIMPLIFIED
LSTM (Keras/TensorFlow) needs a much heavier install for a marginal gain on
a clean synthetic series with strong seasonality. This script uses
statsmodels' SARIMAX (ARIMA + seasonal terms), which is lightweight and a
legitimate production choice for weekly-seasonal reporting data.

TO ADD THE LSTM/PROPHET VARIANTS (once you want the fuller stack):
  - Prophet: `from prophet import Prophet; m = Prophet(weekly_seasonality=True)`
  - LSTM: a small `tf.keras.Sequential([LSTM(32), Dense(1)])` trained on a
    sliding window of the same `report_volume` series — same train/test split
    below, just a different `fit`/`predict` block.
"""
import os
import json
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DAYS = 30


def main():
    df = pd.read_csv(os.path.join(BASE, "data", "raw", "reporting_volume.csv"), parse_dates=["date"])
    df = df.set_index("date")

    train = df["report_volume"][:-TEST_DAYS]
    test = df["report_volume"][-TEST_DAYS:]

    model = SARIMAX(train, order=(2, 1, 2), seasonal_order=(1, 1, 1, 7),
                     enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit(disp=False)

    forecast = fitted.forecast(steps=TEST_DAYS)
    mae = mean_absolute_error(test, forecast)
    mape = mean_absolute_percentage_error(test, forecast)

    print(f"Forecast horizon: {TEST_DAYS} days")
    print(f"MAE:  {mae:.2f} reports/day")
    print(f"MAPE: {mape:.2%}")

    # A simple, explainable SLA-breach-risk rule derived from forecast volume,
    # consistent with the logistic curve used to generate the synthetic labels.
    sla_risk_forecast = 1 / (1 + np.exp(-(forecast - 280) / 15))
    high_risk_days = int((sla_risk_forecast > 0.5).sum())
    print(f"Days in forecast horizon flagged as high SLA-breach risk: {high_risk_days}/{TEST_DAYS}")

    results_dir = os.path.join(BASE, "results")
    os.makedirs(results_dir, exist_ok=True)

    forecast_df = pd.DataFrame({
        "date": test.index,
        "actual_volume": test.values,
        "forecast_volume": forecast.values.round(1),
        "sla_breach_risk_forecast": sla_risk_forecast.round(3).values,
    })
    forecast_df.to_csv(os.path.join(results_dir, "forecast_vs_actual.csv"), index=False)

    with open(os.path.join(results_dir, "forecast_metrics.json"), "w") as f:
        json.dump({"mae": mae, "mape": mape, "high_risk_days": high_risk_days, "horizon_days": TEST_DAYS}, f, indent=2)

    with open(os.path.join(results_dir, "forecast_metrics.md"), "w") as f:
        f.write("# Reporting Volume Forecast — SARIMAX(2,1,2)x(1,1,1,7)\n\n")
        f.write(f"- Forecast horizon: {TEST_DAYS} days\n")
        f.write(f"- MAE: {mae:.2f} reports/day\n")
        f.write(f"- MAPE: {mape:.2%}\n")
        f.write(f"- Days flagged high SLA-breach risk: {high_risk_days}/{TEST_DAYS}\n")

    print(f"\nWrote results to {results_dir}/forecast_metrics.md and forecast_vs_actual.csv")


if __name__ == "__main__":
    main()
