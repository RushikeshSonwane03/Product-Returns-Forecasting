# How to Run the Time Series Analysis Project

This guide provides instructions on how to set up the environment and run the Python scripts for the Product Returns Forecasting project.

## 1. Prerequisites

Before you begin, ensure you have the following installed:

-   Python 3.8 or higher
-   pip (Python package installer)

## 2. Project Setup

1.  **Download the Project Files**: Download all the project files (Python scripts, `./After-Dataset/processed_daily_sales_returns.csv`, and image files) to a local directory on your machine.

2.  **Download the Raw Dataset**: Download the `Product Sales and Returns Dataset.zip` from the Kaggle link provided in the project description:
    `https://www.kaggle.com/datasets/yaminh/product-sales-and-returns-dataset`

3.  **Extract the Raw Dataset**: Unzip the `Product Sales and Returns Dataset.zip` file. Inside, you will find a folder named `Product Sales and Returns Dataset`. Place this folder in the same directory as your project files.

    The directory structure should look something like this:

    ```
    TSA-Project/
    ├── Before-Dataset/
    │   └── order_dataset.csv
    ├── After-Dataset/
    │   └── processed_daily_sales_returns.csv
    ├── Images/
    │   └── daily_returns.png
    │   └── daily_return_rate.png
    │   └── acf_pacf_returns.png
    │   └── acf_pacf_differenced_returns.png
    │   └── holt_winters_forecast.png
    │   └── sarima_forecast.png
    │   └── sarimax_forecast.png
    ├── explore_dataset.py
    ├── visualize_data.py
    ├── analyze_stationarity.py
    ├── implement_models.py
    ├── Report/
    │   └── report.docx
    │   └── report.md
    │   └── report.pdf
    ├── README.md
    └── howtorun.md
    ```

## 3. Install Dependencies

Open your terminal or command prompt, navigate to your project directory (`your_project_folder/`), and install the required Python libraries using pip:

```bash
pip install pandas matplotlib statsmodels scikit-learn
```

## 4. Run the Project Scripts

Execute the Python scripts in the following order to perform data processing, analysis, and model training:

1.  **Data Exploration and Preprocessing**:

    This script loads the raw dataset, performs initial data cleaning, aggregates data into daily sales and returns, and saves the processed data to `./After-Dataset/processed_daily_sales_returns.csv`.

    ```bash
    python explore_dataset.py
    ```

2.  **Data Visualization**:

    This script generates plots of daily returns and return rates, saving them as `./images/daily_returns.png` and `./images/daily_return_rate.png`.

    ```bash
    python visualize_data.py
    ```

3.  **Stationarity Analysis**:

    This script performs ADF and KPSS tests on the returns series (and its differenced version if necessary) and generates ACF/PACF plots, saving them as `./images/acf_pacf_returns.png` and `./images/acf_pacf_differenced_returns.png`.

    ```bash
    python analyze_stationarity.py
    ```

4.  **Model Implementation and Evaluation**:

    This script implements and evaluates the Holt-Winters, SARIMA, and SARIMAX models. It prints evaluation metrics (RMSE, MAE) and generates forecast plots, saving them as `./images/holt_winters_forecast.png`, `./images/sarima_forecast.png`, and `./images/sarimax_forecast.png`.

    ```bash
    python implement_models.py
    ```

## 5. View Reports

After running all the scripts, you can view the comprehensive project report:

-   **Markdown Report**: Open `report.md` in any Markdown viewer or text editor.
-   **PDF Report**: Open `report.pdf` using any PDF viewer.

These files summarize the project, methodology, results, and recommendations.

## 6. Clean Up (Optional)

If you wish to remove the generated files (plots, processed CSV, PDF report), you can manually delete them from your project directory.


