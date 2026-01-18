import streamlit as st
import numpy as np
from model import train_model

st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

st.title("Loan Approval Prediction App")

st.write("Enter applicant details to predict loan approval.")

# Train model once
model, scaler, feature_names = train_model()

# User Inputs (basic demo inputs)
Applicant_Income = st.number_input("Applicant Income", min_value=0)
Coapplicant_Income = st.number_input("Coapplicant Income", min_value=0)
Loan_Amount = st.number_input("Loan Amount", min_value=0)
Loan_Term = st.number_input("Loan Term", min_value=0)
Credit_Score = st.number_input("Credit Score", min_value=0)
DTI_Ratio = st.number_input("DTI Ratio", min_value=0.0)

if st.button("Predict"):
    # VERY IMPORTANT:
    # This input order must match feature engineering logic
    input_data = np.zeros(len(feature_names))
    input_data[0] = Applicant_Income
    input_data[1] = Coapplicant_Income
    input_data[2] = Loan_Amount
    input_data[3] = Loan_Term
    input_data[4] = Credit_Score ** 2
    input_data[5] = DTI_Ratio ** 2

    input_scaled = scaler.transform([input_data])
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Not Approved")
