import streamlit as st
import joblib
import numpy as np

bundle = joblib.load("models/disaster_model.pkl")
model = bundle["model"]
label_encoder = bundle["label_encoder"]
scaler = bundle["scaler"]

st.title("AI-Based Disaster Severity Prediction")

actual = st.number_input("Total Actual Rainfall (mm)")
normal = st.number_input("Total Normal Rainfall (mm)")

if st.button("Predict"):
    deviation = ((actual - normal) / normal) * 100

    input_data = np.array([[actual, normal, deviation]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    severity = label_encoder.inverse_transform(prediction)[0]

    st.success(f"Predicted Severity: {severity}")

    if severity == "High":
        st.error("Allocate Maximum Resources")
    elif severity == "Medium":
        st.warning("Allocate Moderate Resources")
    else:
        st.info("Allocate Minimum Resources")
