import streamlit as st
import pickle
import numpy as np
import os

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient's details below.")

# Load model
model = None

if os.path.exists("model_pickle"):
    with open("model_pickle", "rb") as f:
        model = pickle.load(f)
elif os.path.exists("model_pickle.pkl"):
    with open("model_pickle.pkl", "rb") as f:
        model = pickle.load(f)
else:
    st.error("❌ Model file not found! Please keep 'model_pickle' or 'model_pickle.pkl' in the same folder.")
    st.stop()

# Input fields
age = st.number_input("Age", 1, 120, 45)
sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 80, 250, 120)
chol = st.number_input("Cholesterol", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar >120 mg/dl", [0, 1])
restecg = st.selectbox("Resting ECG", [0, 1, 2])
thalach = st.number_input("Maximum Heart Rate", 60, 250, 150)
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])
thal = st.selectbox("Thal", [0, 1, 2, 3])

if st.button("Predict"):
    features = np.array([[age, sex, cp, trestbps, chol,
                          fbs, restecg, thalach, exang,
                          oldpeak, slope, ca, thal]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    if prediction == 1:
        st.error("⚠️ Heart Disease Detected")
    else:
        st.success("✅ No Heart Disease Detected")

    st.write(f"Probability of No Disease: **{probability[0]*100:.2f}%**")
    st.write(f"Probability of Disease: **{probability[1]*100:.2f}%**")