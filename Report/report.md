# Time Series Analysis Project: Product Returns Forecasting

## 1. Introduction

This report details a time series analysis project focused on forecasting product returns. Leveraging historical sales and return data, the project aims to develop robust forecasting models to predict future return volumes, providing valuable insights for business operations and inventory management.

## 2. Data Description and Preprocessing

The primary dataset used for this project is the "Product Sales and Returns Dataset" from Kaggle. This dataset contains detailed transaction records, including sales and returns information. 

### 2.1 Original Dataset (First 5 rows)

```
Item Name,Category,Version,Item Code,Item ID,Buyer ID,Transaction ID,Date,Final Quantity,Total Revenue,Price Reductions,Refunds,Final Revenue,Sales Tax,Overall Revenue,Refunded Item Count,Purchased Item Count
QID,Product H,32 / B / 30,27-0CD-F44-7E1-0-2F608D7,46567054,3301861,5.36356E+13,14/04/2019,1,74.17,0,0,74.17,14.83,89,0,1
OTH,Product P,32 / B / FtO,37-9D1-AC6-D48-E-F2D4507,16345004,1205940,4.75918E+13,14/02/2019,-1,0,0,-79.17,-79.17,-15.83,-95,-1,0
WHX,Product P,32 / B / FtO,85-2EB-163-D62-5-FC50316,26246865,3342830,9.21172E+13,28/11/2018,-1,0,0,-74.17,-74.17,-14.83,-89,-1,0
RJF,Product P,33 / B / FtO,3D-687-99C-14F-4-661E2E7,42015157,7251983,5.98773E+13,3/3/2019,1,79.17,0,0,79.17,15.83,95,0,1
TSH,Product D,34 / B / FtO,F9-9FA-787-104-B-DCEE379,40522014,9940388,3.65824E+13,26/11/2018,1,74.17,0,0,74.17,14.83,89,0,1
```

### 2.2 Processed Dataset (First 5 rows)

For time series analysis, the raw transaction data was aggregated into daily sales and returns. The 'Date' column was converted to datetime objects and set as the index. Returns were identified by negative 'Refunded Item Count' values, and sales by positive 'Purchased Item Count' values. A 'ReturnRate' was also calculated.

```
Date,Sales,Returns,ReturnRate
2018-11-01,295,0.0,0.0
2018-11-02,229,0.0,0.0
2018-11-03,248,0.0,0.0
2018-11-04,469,0.0,0.0
2018-11-05,301,0.0,0.0
```

## 3. Exploratory Data Analysis (EDA)

Visualizations of daily returns and return rates were generated to understand the time series characteristics, including trends, seasonality, and any unusual patterns.

![Daily Returns Over Time](daily_returns.png)

![Daily Return Rate Over Time](daily_return_rate.png)

## 4. Stationarity Analysis and p-value Checks

Stationarity is a key assumption for many time series models. Augmented Dickey-Fuller (ADF) and KPSS tests were performed to check for stationarity. If non-stationary, differencing was applied.

### 4.1 ADF and KPSS Test Results for Original Returns Series

```
Augmented Dickey-Fuller Test for Returns:
ADF Statistic: -2.6294700681684757
p-value: 0.08705807274502625
Critical Values:
   1%: -3.4703698981001665
   5%: -2.8791138497902193
   10%: -2.576139407751488

KPSS Test for Returns:
KPSS Statistic: 0.28384961645655254
p-value: 0.1
Critical Values:
   10%: 0.347
   5%: 0.463
   2.5%: 0.574
   1%: 0.739
```

Since the p-value for the ADF test (0.087) is greater than 0.05, and for KPSS (0.1) is greater than 0.05 (indicating stationarity), the series appears to be non-stationary (ADF fails to reject null, KPSS fails to reject null). Therefore, first-order differencing was applied.

### 4.2 ADF and KPSS Test Results for Differenced Returns Series

```
Augmented Dickey-Fuller Test for Differenced Returns:
ADF Statistic: -6.1631368081709095
p-value: 7.094153110197203e-08
Critical Values:
   1%: -3.470126426071447
   5%: -2.8790075987120027
   10%: -2.5760826967621644

KPSS Test for Differenced Returns:
KPSS Statistic: 0.20791531517340037
p-value: 0.1
Critical Values:
   10%: 0.347
   5%: 0.463
   2.5%: 0.574
   1%: 0.739
```

After differencing, the ADF p-value (7.09e-08) is significantly less than 0.05, indicating stationarity. The KPSS p-value (0.1) is still greater than 0.05, which also suggests stationarity. This confirms that the differenced series is stationary.

### 4.3 Autocorrelation and Partial Autocorrelation Functions (ACF/PACF)

ACF and PACF plots of the differenced series were used to identify potential orders for ARIMA/SARIMA models.

![ACF and PACF for Differenced Daily Returns](acf_pacf_differenced_returns.png)

## 5. Time Series Model Implementation and Evaluation

Holt-Winters (ETS), SARIMA, and SARIMAX models were implemented and evaluated based on RMSE and MAE. The data was split into an 80% training set and a 20% testing set.

### 5.1 Holt-Winters (Additive) Model

```
--- Holt-Winters Model (Additive) ---
Holt-Winters (Additive) RMSE: 42.325
Holt-Winters (Additive) MAE: 32.553
```

![Holt-Winters Forecast](holt_winters_forecast.png)

### 5.2 SARIMA Model

A SARIMA(1,1,1)(1,0,1,7) model was chosen as a starting point, considering daily data with weekly seasonality (m=7).

```
--- SARIMA Model ---
                                     SARIMAX Results                                     
=========================================================================================
Dep. Variable:                           Returns   No. Observations:                  144
Model:             SARIMAX(1, 1, 1)x(1, 0, 1, 7)   Log Likelihood                -728.747
Date:                           Fri, 15 Aug 2025   AIC                           1467.494
Time:                                   15:18:37   BIC                           1481.983
Sample:                               11-01-2018   HQIC                          1473.381
                                    - 03-24-2019                                         
Covariance Type:                             opg                                         
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
ar.L1          0.2525      0.097      2.610      0.009       0.063       0.442
ma.L1         -0.9300      0.057    -16.370      0.000      -1.041      -0.819
ar.S.L7        0.9651      0.028     34.067      0.000       0.910       1.021
ma.S.L7       -1.0000      0.092    -10.848      0.000      -1.181      -0.819
sigma2      2603.2518   3.54e-05   7.35e+07      0.000    2603.252    2603.252
===================================================================================
Ljung-Box (L1) (Q):                   0.01   Jarque-Bera (JB):               109.90
Prob(Q):                              0.93   Prob(JB):                         0.00
Heteroskedasticity (H):               0.30   Skew:                             1.23
Prob(H) (two-sided):                  0.00   Kurtosis:                         6.69
===================================================================================
Warnings:
[1] Covariance matrix calculated using the outer product of gradients (complex-step).
[2] Covariance matrix is singular or near-singular, with condition number 7.08e+22. Standard errors may be unstable.
SARIMA RMSE: 45.291
SARIMA MAE: 32.670
```

![SARIMA Forecast](sarima_forecast.png)

### 5.3 SARIMAX Model (with Sales as Exogenous Variable)

A SARIMAX(1,1,1)(1,0,1,7) model was also implemented, incorporating 'Sales' as an exogenous variable.

```
--- SARIMAX Model ---
                                     SARIMAX Results                                     
=========================================================================================
Dep. Variable:                           Returns   No. Observations:                  144
Model:             SARIMAX(1, 1, 1)x(1, 0, 1, 7)   Log Likelihood                -728.718
Date:                           Fri, 15 Aug 2025   AIC                           1469.436
Time:                                   15:18:55   BIC                           1486.823
Sample:                               11-01-2018   HQIC                          1476.502
                                    - 03-24-2019                                         
Covariance Type:                             opg                                         
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
Sales          0.0039      0.015      0.261      0.794      -0.025       0.033
ar.L1          0.2563      0.096      2.657      0.008       0.067       0.445
ma.L1         -0.9293      0.056    -16.494      0.000      -1.040      -0.819
ar.S.L7        0.9650      0.028     34.035      0.000       0.909       1.021
ma.S.L7       -1.0000      0.097    -10.283      0.000      -1.191      -0.809
sigma2      2602.6475   3.74e-05   6.97e+07      0.000    2602.647    2602.648
===================================================================================
Ljung-Box (L1) (Q):                   0.01   Jarque-Bera (JB):               114.69
Prob(Q):                              0.92   Prob(JB):                         0.00
Heteroskedasticity (H):               0.30   Skew:                             1.24
Prob(H) (two-sided):                  0.00   Kurtosis:                         6.79
===================================================================================
Warnings:
[1] Covariance matrix calculated using the outer product of gradients (complex-step).
[2] Covariance matrix is singular or near-singular, with condition number 1.7e+23. Standard errors may be unstable.
SARIMAX RMSE: 45.308
SARIMAX MAE: 32.741
```

![SARIMAX Forecast](sarimax_forecast.png)

## 6. Conclusion and Recommendation

Based on the evaluation metrics, the Holt-Winters (Additive) model performed slightly better in terms of RMSE and MAE compared to the SARIMA and SARIMAX models for this specific dataset. The SARIMAX model, while theoretically more powerful with exogenous variables, did not show significant improvement, and the 'Sales' coefficient was not statistically significant (p-value = 0.794).

Therefore, for forecasting daily product returns, the **Holt-Winters (Additive) model** is recommended due to its simplicity and comparable performance. Further refinement of SARIMA/SARIMAX models, including more rigorous parameter tuning and exploration of other exogenous variables or seasonal periods, could potentially yield better results.

## 7. Future Work

- Explore other exogenous variables (e.g., promotional events, holidays) that might influence returns.
- Implement auto_arima for automated SARIMA parameter selection.
- Conduct more advanced residual diagnostics and model validation techniques.
- Investigate other time series models like Prophet or neural network-based approaches.


