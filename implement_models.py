import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt

# Load the processed dataset
df = pd.read_csv("./After-Dataset/processed_daily_sales_returns.csv", index_col="Date", parse_dates=True)

# Use the Returns column for analysis
returns_series = df["Returns"]

# Prepare exogenous variable (Sales)
exog_series = df["Sales"]

# Split data into train and test sets (last 20% for testing)
train_size = int(len(returns_series) * 0.8)
train, test = returns_series[0:train_size], returns_series[train_size:]
exog_train, exog_test = exog_series[0:train_size], exog_series[train_size:]

print(f"Train set size: {len(train)}")
print(f"Test set size: {len(test)}")

# --- Holt-Winters (ETS) Model ---
print("\n--- Holt-Winters Model (Additive) ---")
# Fit additive model
fit1 = ExponentialSmoothing(train, seasonal_periods=7, trend="add", seasonal="add").fit()
pred1 = fit1.forecast(len(test))
rmse1 = np.sqrt(mean_squared_error(test, pred1))
mae1 = mean_absolute_error(test, pred1)
print(f"Holt-Winters (Additive) RMSE: {rmse1:.3f}")
print(f"Holt-Winters (Additive) MAE: {mae1:.3f}")

# Plot Holt-Winters forecasts
plt.figure(figsize=(14, 7))
plt.plot(train.index, train, label="Train Data")
plt.plot(test.index, test, label="Actual Returns")
plt.plot(test.index, pred1, label="Holt-Winters (Additive) Forecast")
plt.title("Holt-Winters Forecasting of Daily Returns")
plt.xlabel("Date")
plt.ylabel("Number of Returns")
plt.legend()
plt.grid(True)
plt.savefig("./images/holt_winters_forecast.png")
plt.close()
print("Holt-Winters forecast plot saved as holt_winters_forecast.png")

# --- SARIMA Model ---
print("\n--- SARIMA Model ---")
# For SARIMA, we need to determine p, d, q, P, D, Q, m
# From previous stationarity analysis, d=1 seems appropriate. Let\'s assume seasonal period m=7 (weekly)
# For p,q,P,Q, we can use auto_arima or manual inspection of ACF/PACF of differenced series
# For simplicity, let\'s start with a common SARIMA order and then refine if needed.
# (p,d,q)(P,D,Q)m
# Let\'s try (1,1,1)(1,0,1,7) as a starting point, based on common patterns for daily data with weekly seasonality.

# Suppress warnings for SARIMAX
import warnings
warnings.filterwarnings("ignore")

try:
    sarima_model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7), enforce_stationarity=False, enforce_invertibility=False)
    sarima_fit = sarima_model.fit(disp=False)
    print(sarima_fit.summary())

    sarima_pred = sarima_fit.forecast(len(test))
    rmse_sarima = np.sqrt(mean_squared_error(test, sarima_pred))
    mae_sarima = mean_absolute_error(test, sarima_pred)
    print(f"SARIMA RMSE: {rmse_sarima:.3f}")
    print(f"SARIMA MAE: {mae_sarima:.3f}")

    # Plot SARIMA forecasts
    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train, label="Train Data")
    plt.plot(test.index, test, label="Actual Returns")
    plt.plot(test.index, sarima_pred, label="SARIMA Forecast")
    plt.title("SARIMA Forecasting of Daily Returns")
    plt.xlabel("Date")
    plt.ylabel("Number of Returns")
    plt.legend()
    plt.grid(True)
    plt.savefig("./images/sarima_forecast.png")
    plt.close()
    print("SARIMA forecast plot saved as sarima_forecast.png")

except Exception as e:
    print(f"Error fitting SARIMA model: {e}")

# --- SARIMAX Model ---
print("\n--- SARIMAX Model ---")
try:
    sarimax_model = SARIMAX(train, exog=exog_train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7), enforce_stationarity=False, enforce_invertibility=False)
    sarimax_fit = sarimax_model.fit(disp=False)
    print(sarimax_fit.summary())

    sarimax_pred = sarimax_fit.forecast(len(test), exog=exog_test)
    rmse_sarimax = np.sqrt(mean_squared_error(test, sarimax_pred))
    mae_sarimax = mean_absolute_error(test, sarimax_pred)
    print(f"SARIMAX RMSE: {rmse_sarimax:.3f}")
    print(f"SARIMAX MAE: {mae_sarimax:.3f}")

    # Plot SARIMAX forecasts
    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train, label="Train Data")
    plt.plot(test.index, test, label="Actual Returns")
    plt.plot(test.index, sarimax_pred, label="SARIMAX Forecast")
    plt.title("SARIMAX Forecasting of Daily Returns (with Sales as Exog)")
    plt.xlabel("Date")
    plt.ylabel("Number of Returns")
    plt.legend()
    plt.grid(True)
    plt.savefig("./images/sarimax_forecast.png")
    plt.close()
    print("SARIMAX forecast plot saved as sarimax_forecast.png")

except Exception as e:
    print(f"Error fitting SARIMAX model: {e}")

print("\nModel implementation complete.")


