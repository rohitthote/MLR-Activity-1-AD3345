import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California House Price Prediction")
st.write("Multiple Linear Regression Based Prediction System")

@st.cache_data
def load_data():
    df = pd.read_csv("california_housing_train.csv")

    df["AveRooms"] = df["total_rooms"] / df["households"]
    df["AveBedrms"] = df["total_bedrooms"] / df["households"]
    df["AveOccup"] = df["population"] / df["households"]

    df = df.rename(columns={
        "longitude": "Longitude",
        "latitude": "Latitude",
        "housing_median_age": "HouseAge",
        "median_income": "MedInc",
        "median_house_value": "MedHouseVal",
        "population": "Population"
    })

    return df

df = load_data()

features = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

X = df[features]
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("R² Score", f"{r2_score(y_test, predictions):.4f}")
col2.metric("MAE", f"${mean_absolute_error(y_test, predictions):,.2f}")
col3.metric(
    "RMSE",
    f"${np.sqrt(mean_squared_error(y_test, predictions)):,.2f}"
)

st.divider()

st.subheader("Enter House Details")

c1, c2 = st.columns(2)

with c1:
    income = st.number_input("Median Income", 0.1, 20.0, 5.0)
    age = st.number_input("House Age", 1.0, 52.0, 20.0)
    rooms = st.number_input("Average Rooms", 1.0, 20.0, 6.0)
    bedrooms = st.number_input("Average Bedrooms", 0.5, 10.0, 1.0)

with c2:
    population = st.number_input("Population", 1, 50000, 1000)
    occupancy = st.number_input("Average Occupancy", 0.5, 20.0, 3.0)
    latitude = st.number_input("Latitude", 32.0, 42.0, 37.0)
    longitude = st.number_input("Longitude", -125.0, -114.0, -122.0)

if st.button("Predict House Price", type="primary"):

    new_house = pd.DataFrame([{
        "MedInc": income,
        "HouseAge": age,
        "AveRooms": rooms,
        "AveBedrms": bedrooms,
        "Population": population,
        "AveOccup": occupancy,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    result = model.predict(new_house)[0]

    st.success(f"Predicted House Value: ${result:,.2f}")
    st.info(f"Approximate price: ${result * 100000:,.2f}")
    
st.caption("Developed using Python, Pandas and Scikit-learn.")
