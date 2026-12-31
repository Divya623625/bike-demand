from datetime import date
import pandas as pd
import requests
import streamlit as st

st.title("Bike Demand Dashboard")

day = st.date_input("Select date", date(2012, 11, 5),
                    min_value=date(2012, 10, 1), max_value=date(2012, 12, 31))

response = requests.get("http://127.0.0.1:8000/day", params={"day": str(day)})
if response.status_code != 200:
    st.error("No data for this date")
    st.stop()

df = pd.DataFrame(response.json()).set_index("hour")

st.metric("Total predicted rentals", f"{df['predicted'].sum():,}")

st.subheader("Predicted vs actual")
st.line_chart(df)

st.subheader("Busiest hours (predicted)")
for hour, row in df.nlargest(3, "predicted").iterrows():
    st.write(f"{hour}:00, about {int(row['predicted'])} rentals")