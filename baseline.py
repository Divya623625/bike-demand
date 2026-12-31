import pandas as pd

df = pd.read_csv("hour.csv", parse_dates=["dteday"])
df = df.sort_values(["dteday", "hr"])

# Baseline: average of the last 7 records for the same hour
df["baseline"] = df.groupby("hr")["cnt"].transform(
    lambda s: s.shift(1).rolling(7).mean()
)

# Test period: October to December 2012
test = df[df["dteday"] >= "2012-10-01"]

mae = (test["cnt"] - test["baseline"]).abs().mean()
print(f"Baseline MAE: {mae:.1f} rentals")