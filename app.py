import streamlit as st
st.write("THIS IS THE Electricity APP")
st.title("Electricity consumption Prediction")
import pickle
import pandas as pd

# Load Model
model = pickle.load(open("electricity_model.pkl", "rb"))

st.title("Electricity Consumption Prediction")

rooms = st.number_input("Number of Rooms", min_value=1)

residents = st.number_input("Number of Residents", min_value=1)

area = st.number_input("House Area (sqft)", min_value=300)

temperature = st.number_input("Temperature (°C)", min_value=15)

if st.button("Predict"):

    data = pd.DataFrame([[
        rooms,
        residents,
        area,
        temperature
    ]],
    columns=[
        "Rooms",
        "Residents",
        "Area_sqft",
        "Temperature"
    ])

    prediction = model.predict(data)

    st.success(
        f"Predicted Electricity Consumption: {prediction[0]:.2f} Units"
    )