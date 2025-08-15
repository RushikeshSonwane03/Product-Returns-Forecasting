import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Load the processed dataset
df = pd.read_csv("./After-Dataset/processed_daily_sales_returns.csv", index_col="Date", parse_dates=True)

# Use the Returns column for analysis
returns_series = df["Returns"]

# Perform ADF test
print("\nAugmented Dickey-Fuller Test for Returns:")
adf_result = adfuller(returns_series)
print(f"ADF Statistic: {adf_result[0]}")
print(f"p-value: {adf_result[1]}")
print("Critical Values:")
for key, value in adf_result[4].items():
    print(f"   {key}: {value}")

# Perform KPSS test
print("\nKPSS Test for Returns:")
kpss_result = kpss(returns_series, regression="c", nlags="auto")
print(f"KPSS Statistic: {kpss_result[0]}")
print(f"p-value: {kpss_result[1]}")
print("Critical Values:")
for key, value in kpss_result[3].items():
    print(f"   {key}: {value}")

# Apply first differencing if needed (based on ADF result)
if adf_result[1] > 0.05:
    returns_series_diff = returns_series.diff().dropna()
    print("\nAugmented Dickey-Fuller Test for Differenced Returns:")
    adf_diff_result = adfuller(returns_series_diff)
    print(f"ADF Statistic: {adf_diff_result[0]}")
    print(f"p-value: {adf_diff_result[1]}")
    print("Critical Values:")
    for key, value in adf_diff_result[4].items():
        print(f"   {key}: {value}")

    print("\nKPSS Test for Differenced Returns:")
    kpss_diff_result = kpss(returns_series_diff, regression="c", nlags="auto")
    print(f"KPSS Statistic: {kpss_diff_result[0]}")
    print(f"p-value: {kpss_diff_result[1]}")
    print("Critical Values:")
    for key, value in kpss_diff_result[3].items():
        print(f"   {key}: {value}")

    # Plot ACF and PACF for differenced series
    plt.figure(figsize=(12, 8))
    plt.subplot(211)
    plot_acf(returns_series_diff, ax=plt.gca(), lags=40)
    plt.title("Autocorrelation Function (ACF) for Differenced Daily Returns")
    plt.subplot(212)
    plot_pacf(returns_series_diff, ax=plt.gca(), lags=40)
    plt.title("Partial Autocorrelation Function (PACF) for Differenced Daily Returns")
    plt.tight_layout()
    plt.savefig("./images/acf_pacf_differenced_returns.png")
    plt.close()
    print("ACF and PACF plots for differenced series saved as acf_pacf_differenced_returns.png")
else:
    # Plot ACF and PACF for original series if already stationary
    plt.figure(figsize=(12, 8))
    plt.subplot(211)
    plot_acf(returns_series, ax=plt.gca(), lags=40)
    plt.title("Autocorrelation Function (ACF) for Daily Returns")
    plt.subplot(212)
    plot_pacf(returns_series, ax=plt.gca(), lags=40)
    plt.title("Partial Autocorrelation Function (PACF) for Daily Returns")
    plt.tight_layout()
    plt.savefig("./images/acf_pacf_returns.png")
    plt.close()
    print("ACF and PACF plots saved as acf_pacf_returns.png")


