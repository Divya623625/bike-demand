from datetime import date
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

model = XGBRegressor()
model.load_model("model.json")
data = pd.read_csv("hour.csv")

st.title("Bike Demand Dashboard")
day = st.date_input("Select date", date(2012, 11, 5),
                    min_value=date(2012, 10, 1), max_value=date(2012, 12, 31))

rows = data[data["dteday"] == str(day)]
predicted = model.predict(rows[model.get_booster().feature_names]).clip(0)
df = pd.DataFrame({"predicted": predicted.round(),
                   "actual": rows["cnt"].values}, index=rows["hr"].values)

st.metric("Total predicted rentals", f"{int(df['predicted'].sum()):,}")
st.subheader("Predicted vs actual")
st.line_chart(df)
st.subheader("Busiest hours (predicted)")
for hour, row in df.nlargest(3, "predicted").iterrows():
    st.write(f"{hour}:00, about {int(row['predicted'])} rentals")