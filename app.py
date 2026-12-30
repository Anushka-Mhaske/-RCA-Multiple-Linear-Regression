
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("multiple_linear_regression_model.pkl")

st.set_page_config(page_title="California House Price Prediction", page_icon="🏠")

st.title("🏠 California House Price Prediction")
st.write("Enter the house details below to predict its median value.")

# Input fields
med_inc = st.number_input("Median Income", min_value=0.0, value=5.0)
ave_rooms = st.number_input("Average Rooms", min_value=0.0, value=6.0)
house_age = st.number_input("House Age", min_value=0.0, value=25.0)
ave_occup = st.number_input("Average Occupancy", min_value=0.0, value=3.0)
population = st.number_input("Population", min_value=0.0, value=1200.0)

if st.button("Predict House Price"):
    input_data = pd.DataFrame([{
        "MedInc": med_inc,
        "AveRooms": ave_rooms,
        "HouseAge": house_age,
        "AveOccup": ave_occup,
        "Population": population
    }])

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Median House Value: ${prediction * 100000:,.2f}")
    st.info(f"Value in dataset units: {prediction:.3f}")
