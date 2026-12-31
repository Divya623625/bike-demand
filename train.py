import pandas as pd
from xgboost import XGBRegressor

df = pd.read_csv("hour.csv", parse_dates=["dteday"])

features = ["season", "yr", "mnth", "hr", "holiday", "weekday",
            "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]

# Train on the past, test on the last three months
train = df[df["dteday"] < "2012-10-01"]
test = df[df["dteday"] >= "2012-10-01"]

model = XGBRegressor(n_estimators=500, learning_rate=0.05,
                     max_depth=6, random_state=42)
model.fit(train[features], train["cnt"])

predictions = model.predict(test[features]).clip(0)
mae = (test["cnt"] - predictions).abs().mean()
print(f"XGBoost MAE: {mae:.1f} rentals")

model.save_model("model.json")