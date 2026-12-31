from datetime import date
import pandas as pd
from fastapi import FastAPI
from xgboost import XGBRegressor

app = FastAPI()
model = XGBRegressor()
model.load_model("model.json")

def get_season(d):
    md = (d.month, d.day)
    if md < (3, 21) or md >= (12, 21): return 1
    if md < (6, 21): return 2
    if md < (9, 23): return 3
    return 4

@app.get("/predict")
def predict(day: date, hour: int, temp_c: float, feels_like_c: float,
            humidity: float, wind_speed: float,
            weather: int = 1, holiday: bool = False):
    weekday = (day.weekday() + 1) % 7   # dataset uses Sunday = 0
    row = {
        "season": get_season(day),
        "yr": 0 if day.year <= 2011 else 1,
        "mnth": day.month,
        "hr": hour,
        "holiday": int(holiday),
        "weekday": weekday,
        "workingday": int(weekday not in (0, 6) and not holiday),
        "weathersit": weather,
        "temp": (temp_c + 8) / 47,
        "atemp": (feels_like_c + 16) / 66,
        "hum": humidity / 100,
        "windspeed": wind_speed / 67,
    }
    result = model.predict(pd.DataFrame([row]))[0]
    return {"predicted_rentals": max(0, round(float(result)))}

from fastapi import HTTPException

data = pd.read_csv("hour.csv")

@app.get("/day")
def day_view(day: date):
    rows = data[data["dteday"] == str(day)]
    if rows.empty:
        raise HTTPException(status_code=404, detail="No data for this date")
    predicted = model.predict(rows[model.get_booster().feature_names]).clip(0)
    return {
        "hour": rows["hr"].tolist(),
        "predicted": [round(float(p)) for p in predicted],
        "actual": rows["cnt"].tolist(),
    }