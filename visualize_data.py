import pandas as pd
import matplotlib.pyplot as plt

# Load the processed dataset
df = pd.read_csv("./After-Dataset/processed_daily_sales_returns.csv", index_col="Date", parse_dates=True)

# Plot Daily Returns
plt.figure(figsize=(12, 6))
plt.plot(df["Returns"])
plt.title("Daily Returns Over Time")
plt.xlabel("Date")
plt.ylabel("Number of Returns")
plt.grid(True)
plt.savefig("daily_returns.png")
plt.close()

# Plot Daily Return Rate
plt.figure(figsize=(12, 6))
plt.plot(df["ReturnRate"])
plt.title("Daily Return Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Return Rate")
plt.grid(True)
plt.savefig("daily_return_rate.png")
plt.close()

print("Plots saved as daily_returns.png and daily_return_rate.png")


