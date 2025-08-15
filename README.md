# Time Series Analysis Project: Product Returns Forecasting

## Project Overview

This project focuses on forecasting product returns using time series analysis techniques. The goal is to predict future return volumes based on historical sales and return data, providing actionable insights for businesses to optimize inventory, manage logistics, and improve customer satisfaction.

## Dataset

The primary dataset used is the "Product Sales and Returns Dataset" obtained from Kaggle. It contains transactional data, including `OrderDate`, `OrderType` (Sale/Return), `Refunded Item Count`, and `Purchased Item Count`, among other details.

## Methodology

The project follows a standard time series analysis methodology:

1.  **Data Preprocessing**: Aggregating raw transaction data into daily time series for sales and returns. Calculation of `ReturnRate`.
2.  **Exploratory Data Analysis (EDA)**: Visualizing daily returns and return rates to identify trends, seasonality, and patterns.
3.  **Stationarity Analysis**: Performing Augmented Dickey-Fuller (ADF) and KPSS tests to check for stationarity. Differencing the series if necessary to achieve stationarity. Analyzing Autocorrelation Function (ACF) and Partial Autocorrelation Function (PACF) plots to determine model orders.
4.  **Model Implementation**: Implementing and evaluating the following time series models:
    *   **Holt-Winters (Exponential Smoothing)**: An additive model was used due to the presence of zero values in the returns data.
    *   **SARIMA (Seasonal Autoregressive Integrated Moving Average)**: A seasonal ARIMA model to capture both non-seasonal and seasonal patterns.
    *   **SARIMAX (Seasonal Autoregressive Integrated Moving Average with Exogenous Regressors)**: An extension of SARIMA that includes external regressors (in this case, daily sales) to improve forecasting accuracy.
5.  **Model Evaluation**: Assessing model performance using Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE) on a held-out test set.
6.  **P-value Checks**: Verifying statistical significance of model coefficients and conducting Ljung-Box test on residuals to ensure white noise.

## Project Structure

-   `./After-Dataset/processed_daily_sales_returns.csv`: The preprocessed dataset containing daily sales, returns, and return rates.
-   `explore_dataset.py`: Python script for initial data loading, preprocessing, and aggregation.
-   `visualize_data.py`: Python script for generating time series plots of daily returns and return rates.
-   `analyze_stationarity.py`: Python script for performing ADF/KPSS tests and plotting ACF/PACF for stationarity analysis.
-   `implement_models.py`: Python script containing the implementation of Holt-Winters, SARIMA, and SARIMAX models, along with their evaluation.
-   `./Report/report.docx`: Project report in Document format.
-   `./Report/report.md`: Comprehensive project report in Markdown format.
-   `./Report/report.pdf`: PDF version of the project report.
-   `./images/daily_returns.png`: Plot of daily returns over time.
-   `./images/daily_return_rate.png`: Plot of daily return rate over time.
-   `./images/acf_pacf_returns.png`: ACF and PACF plots for the original returns series.
-   `./images/acf_pacf_differenced_returns.png`: ACF and PACF plots for the differenced returns series.
-   `./images/holt_winters_forecast.png`: Forecast plot from the Holt-Winters model.
-   `./images/sarima_forecast.png`: Forecast plot from the SARIMA model.
-   `./images/sarimax_forecast.png`: Forecast plot from the SARIMAX model.
-   `README.md`: This file.
-   `howtorun.md`: Instructions on how to set up and run the project.

## Key Findings and Recommendation

The Holt-Winters (Additive) model demonstrated slightly better performance in terms of RMSE and MAE compared to SARIMA and SARIMAX for this dataset. The exogenous variable (Sales) in the SARIMAX model did not show statistical significance. Therefore, the Holt-Winters (Additive) model is recommended for its simplicity and effective forecasting capability for product returns.

## Future Enhancements

-   Explore additional exogenous variables (e.g., promotional events, holidays).
-   Automate SARIMA parameter selection using `auto_arima`.
-   Investigate other advanced time series models like Prophet or neural network-based approaches.


