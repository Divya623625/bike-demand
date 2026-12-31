from getpass import getpass
import pandas as pd
from sqlalchemy import create_engine, URL
from xgboost import XGBRegressor

LIMIT = 60  # flag if the 7-day average error goes above this

model = XGBRegressor()
model.load_model("model.json")

df = pd.read_csv("hour.csv")
test = df[df["dteday"] >= "2012-10-01"]

url = URL.create("postgresql+psycopg2", username="postgres",
                 password=getpass("Postgres password: "),
                 host="localhost", port=5432, database="bikedb")
engine = create_engine(url)

daily_errors = []
table_mode = "replace"   # start fresh on the first day

for day, rows in test.groupby("dteday"):
    predicted = model.predict(rows[model.get_booster().feature_names]).clip(0)
    result = rows[["dteday", "hr", "cnt"]].copy()
    result["predicted"] = predicted.round()
    result.to_sql("predictions", engine, if_exists=table_mode, index=False)
    table_mode = "append"

    daily_errors.append((result["cnt"] - result["predicted"]).abs().mean())
    recent = daily_errors[-7:]
    average = sum(recent) / len(recent)
    status = "FLAG FOR RETRAINING" if len(recent) == 7 and average > LIMIT else "OK"
    print(f"{day}  7-day MAE: {average:.1f}  {status}")