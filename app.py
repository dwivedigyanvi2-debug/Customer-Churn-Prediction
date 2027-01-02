import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor")
st.title("Customer Churn Predictor")
st.write("Enter customer details to estimate the chance of churn.")

model = joblib.load("models/churn_model.joblib")

yes_no = ["Yes", "No"]
svc = ["Yes", "No", "No internet service"]

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", [0, 1])
    partner = st.selectbox("Partner", yes_no)
    dependents = st.selectbox("Dependents", yes_no)
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone service", yes_no)
    multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online security", svc)
with col2:
    backup = st.selectbox("Online backup", svc)
    protection = st.selectbox("Device protection", svc)
    support = st.selectbox("Tech support", svc)
    tv = st.selectbox("Streaming TV", svc)
    movies = st.selectbox("Streaming movies", svc)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless billing", yes_no)
    payment = st.selectbox("Payment method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0)

total = tenure * monthly  # simple estimate of total charges

if st.button("Predict"):
    row = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])
    prob = model.predict_proba(row)[0][1]
    st.metric("Churn probability", f"{prob:.1%}")
    if prob >= 0.5:
        st.error("This customer is likely to churn.")
    else:
        st.success("This customer is likely to stay.")
