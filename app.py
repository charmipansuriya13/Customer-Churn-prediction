import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "churn_scaler.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "churn_features.pkl")

st.title("📊 Telecom Customer Churn Prediction")
st.write(
    "Enter customer details to estimate whether the customer is likely "
    "to leave the telecom service."
)

required_files = [MODEL_PATH, SCALER_PATH, FEATURES_PATH]
missing_files = [file for file in required_files if not os.path.exists(file)]

if missing_files:
    st.error(
        "Model files are missing. Make sure these files are inside the "
        "'models' folder: churn_model.pkl, churn_scaler.pkl, churn_features.pkl."
    )
    st.stop()

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_info = joblib.load(FEATURES_PATH)
    return model, scaler, feature_info

model, scaler, feature_info = load_artifacts()

scale_cols = feature_info["scale_cols"]
feature_columns = feature_info["feature_columns"]

st.subheader("Customer Information")

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        num_dependents = st.number_input(
            "Number of Dependents", min_value=0, max_value=20, value=0
        )
        estimated_salary = st.number_input(
            "Estimated Salary", min_value=0.0, value=30000.0, step=1000.0
        )
        telecom_partner = st.selectbox(
            "Telecom Partner",
            ["Airtel", "BSNL", "Reliance Jio", "Vodafone"]
        )
        registration_year = st.number_input(
            "Registration Year", min_value=2000, max_value=2035, value=2023
        )

    with col2:
        calls_made = st.number_input(
            "Calls Made", min_value=0.0, value=50.0, step=1.0
        )
        sms_sent = st.number_input(
            "SMS Sent", min_value=0.0, value=20.0, step=1.0
        )
        data_used = st.number_input(
            "Data Used", min_value=0.0, value=10.0, step=0.5
        )
        registration_month = st.selectbox(
            "Registration Month", list(range(1, 13)), index=0
        )

    submitted = st.form_submit_button(
        "Predict Churn", use_container_width=True
    )

if submitted:
    gender_value = 0 if gender == "Female" else 1

    input_data = {
        "gender": gender_value,
        "age": age,
        "num_dependents": num_dependents,
        "estimated_salary": estimated_salary,
        "calls_made": calls_made,
        "sms_sent": sms_sent,
        "data_used": data_used,
        "telecom_partner_Airtel": int(telecom_partner == "Airtel"),
        "telecom_partner_BSNL": int(telecom_partner == "BSNL"),
        "telecom_partner_Reliance Jio": int(
            telecom_partner == "Reliance Jio"
        ),
        "telecom_partner_Vodafone": int(telecom_partner == "Vodafone"),
        "registration_year": registration_year,
        "registration_month": registration_month
    }

    input_df = pd.DataFrame([input_data])

    # Match the exact feature order used during model training.
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    # Convert scaled columns to float so scaled decimal values can be stored.
    input_df[scale_cols] = input_df[scale_cols].astype(float)

    # Apply the scaler saved from model training.
    input_df[scale_cols] = scaler.transform(input_df[scale_cols])

    prediction = int(model.predict(input_df)[0])

    st.divider()

    if prediction == 1:
        st.error("⚠️ Prediction: Customer is likely to churn.")
    else:
        st.success("✅ Prediction: Customer is likely to stay.")

    if hasattr(model, "predict_proba"):
        churn_probability = float(model.predict_proba(input_df)[0][1])
        st.metric(
            "Estimated Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )
        st.progress(max(0.0, min(1.0, churn_probability)))

    st.caption(
        "This is a machine-learning estimate, not a guarantee of customer behaviour."
    )
