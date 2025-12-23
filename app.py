import streamlit as st
import pickle
import numpy as np

# Load model & scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('sc.pkl', 'rb'))

st.title("Height Prediction App")

weight = st.number_input("Enter Weight (kg)", min_value=1.0)

if st.button("Predict Height"):
    scaled_weight = scaler.transform([[weight]])
    height = model.predict(scaled_weight)
    st.success(f"Predicted Height: {height[0]:.2f}")

