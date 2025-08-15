import pandas as pd

# Load the dataset
df = pd.read_csv("./Before-Dataset/order_dataset.csv")

# Display basic information
print("Dataset Head:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nDataset Description:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

# Convert \'Date\' to datetime and set as index
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True) # Specify dayfirst=True for correct parsing
df.set_index("Date", inplace=True)

# Create daily returns and return rate
# A return is indicated by a negative value in \'Refunded Item Count\'
daily_returns = df[df["Refunded Item Count"] < 0].groupby(pd.Grouper(freq="D"))["Refunded Item Count"].sum().abs().fillna(0)
# A sale is indicated by a positive value in \'Purchased Item Count\'
daily_sales = df[df["Purchased Item Count"] > 0].groupby(pd.Grouper(freq="D"))["Purchased Item Count"].sum().fillna(0)


daily_returns_df = pd.DataFrame({"Returns": daily_returns})
daily_sales_df = pd.DataFrame({"Sales": daily_sales})

# Merge sales and returns dataframes
merged_df = pd.merge(daily_sales_df, daily_returns_df, left_index=True, right_index=True, how="outer").fillna(0)
merged_df["ReturnRate"] = merged_df["Returns"] / merged_df["Sales"]
merged_df["ReturnRate"] = merged_df["ReturnRate"].replace([float("inf"), -float("inf")], 0).fillna(0) # Handle division by zero and inf

print("\nDaily Returns and Sales Head:")
print(merged_df.head())

# Save processed data to CSV
merged_df.to_csv("./After-Dataset/processed_daily_sales_returns.csv")

print("\nProcessed daily sales and returns data saved to processed_daily_sales_returns.csv")


