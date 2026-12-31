from datetime import date

import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

st.set_page_config(page_title="Bike Demand Forecast", page_icon="🚲", layout="wide")

TEST_START, TEST_END = date(2012, 10, 1), date(2012, 12, 31)
WEATHER = {"Clear": 1, "Mist or cloudy": 2, "Light rain or snow": 3, "Heavy rain or snow": 4}


@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model("model.json")
    return model


@st.cache_data
def load_data():
    data = pd.read_csv("hour.csv", parse_dates=["dteday"])
    model = load_model()
    features = model.get_booster().feature_names
    data["predicted"] = model.predict(data[features]).clip(0).round()
    data["error"] = (data["cnt"] - data["predicted"]).abs()
    return data


model = load_model()
data = load_data()
test = data[data["dteday"] >= str(TEST_START)]

# ---------- Sidebar ----------
st.sidebar.title("🚲 Bike Demand")
page = st.sidebar.radio("Go to", ["Daily forecast", "What if?", "Model health"])
st.sidebar.divider()


def daily_forecast():
    day = st.sidebar.date_input("Date", date(2012, 11, 5),
                                min_value=TEST_START, max_value=TEST_END)
    start, end = st.sidebar.slider("Hours", 0, 23, (0, 23))
    show_actual = st.sidebar.toggle("Show actual rentals", value=True)

    st.title(f"Forecast for {day:%A, %d %B %Y}")
    rows = test[(test["dteday"] == str(day)) & test["hr"].between(start, end)]
    if rows.empty:
        st.info("No records for these hours. Widen the hour range in the sidebar.")
        return

    peak = rows.loc[rows["predicted"].idxmax()]
    a, b, c, d = st.columns(4)
    a.metric("Predicted rentals", f"{rows['predicted'].sum():,.0f}")
    b.metric("Actual rentals", f"{rows['cnt'].sum():,.0f}")
    c.metric("Busiest hour", f"{int(peak['hr']):02d}:00")
    d.metric("Average miss per hour", f"{rows['error'].mean():.0f}")

    chart = rows.set_index("hr")[["predicted", "cnt"]].rename(columns={"cnt": "actual"})
    if not show_actual:
        chart = chart[["predicted"]]
    st.line_chart(chart, x_label="Hour of day", y_label="Rentals")

    left, right = st.columns(2)
    left.subheader("Busiest hours")
    for _, r in rows.nlargest(3, "predicted").iterrows():
        left.write(f"{int(r['hr']):02d}:00, about {int(r['predicted'])} rentals")
    right.subheader("Quietest hours")
    for _, r in rows.nsmallest(3, "predicted").iterrows():
        right.write(f"{int(r['hr']):02d}:00, about {int(r['predicted'])} rentals")

    st.download_button("Download this forecast", chart.to_csv(),
                       file_name=f"forecast_{day}.csv", mime="text/csv")


def what_if():
    weather = st.sidebar.selectbox("Weather", list(WEATHER))
    temp = st.sidebar.slider("Temperature (°C)", -8, 39, 18)
    humidity = st.sidebar.slider("Humidity (%)", 0, 100, 60)
    wind = st.sidebar.slider("Wind speed", 0, 57, 12)
    month = st.sidebar.slider("Month", 1, 12, 6)
    day_type = st.sidebar.radio("Day", ["Working day", "Weekend"])

    st.title("What if the weather changes?")
    st.write("Choose conditions in the sidebar to see how demand shifts through the day.")

    working = day_type == "Working day"
    season = [1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 1][month - 1]
    rows = pd.DataFrame({
        "season": season, "yr": 1, "mnth": month, "hr": range(24),
        "holiday": 0, "weekday": 2 if working else 6, "workingday": int(working),
        "weathersit": WEATHER[weather], "temp": (temp + 8) / 47,
        # "Feels like" is assumed equal to the temperature
        "atemp": (temp + 16) / 66, "hum": humidity / 100, "windspeed": wind / 67,
    })
    predicted = model.predict(rows[model.get_booster().feature_names]).clip(0)

    a, b = st.columns(2)
    a.metric("Rentals in the day", f"{predicted.sum():,.0f}")
    b.metric("Busiest hour", f"{int(predicted.argmax()):02d}:00")
    st.bar_chart(pd.DataFrame({"predicted": predicted.round()}),
                 x_label="Hour of day", y_label="Rentals")


def model_health():
    limit = st.sidebar.slider("Retraining limit (average miss)", 30, 90, 60)

    st.title("Is the model still accurate?")
    st.write("Tested on October to December 2012, which the model did not train on.")

    daily = test.groupby("dteday")["error"].mean()
    weekly = daily.rolling(7).mean()
    flagged = weekly[weekly > limit]

    a, b, c = st.columns(3)
    a.metric("Average miss per hour", f"{test['error'].mean():.1f}")
    b.metric("Baseline miss", "80.0")
    c.metric("Days flagged", len(flagged))

    st.line_chart(pd.DataFrame({"7-day average miss": weekly, "limit": limit}).dropna())

    if flagged.empty:
        st.success("No days are above the limit.")
    else:
        st.warning("These days need attention")
        st.dataframe(pd.DataFrame({
            "Date": flagged.index.date,
            "7-day average miss": flagged.round(1).values,
        }), hide_index=True)


{"Daily forecast": daily_forecast, "What if?": what_if, "Model health": model_health}[page]()

st.sidebar.divider()
st.sidebar.caption("Data: UCI Bike Sharing, Washington, D.C., 2011 and 2012.")