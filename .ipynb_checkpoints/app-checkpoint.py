import streamlit as st
import joblib
import pandas as pd

model = joblib.load("loan_stacking_model.joblib")
scaler = joblib.load("scaler.joblib")
feature_columns = joblib.load("feature_columns.joblib")

st.title("Welcome to the Loan Approval Predictor App")
st.divider()

st.markdown("""Predict whether a loan application will be **APPROVED or REJECTED** using a **Stacking Ensemble** trained on the Kaggle loan approval dataset.
**Model Information**
- 🧠 Algorithm: Stacking Ensemble with a Logistic Regression meta-model
- 🌲 Base models: Logistic Regression, Random Forest and XGBoost
- 📊 Evaluation: Accuracy, Precision, Recall, F1 Score, Confusion Matrix & ROC Curve""")

st.divider()

st.write(
    "Please enter the **applicant** details and click **Predict** to check whether the loan will be approved."
)

st.divider()

no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=2)

education = st.selectbox("Education", ["graduate", "not graduate"])

self_employed = st.selectbox("Self Employed", ["no", "yes"])

income_annum = st.number_input("Enter Annual Income", min_value=0, max_value=10000000, value=5000000, step=50000)

loan_amount = st.number_input("Enter Loan Amount", min_value=0, max_value=40000000, value=10000000, step=50000)

loan_term = st.number_input("Enter Loan Term (years)", min_value=1, max_value=20, value=10, step=1)

cibil_score = st.number_input("Enter CIBIL Score", min_value=300, max_value=900, value=650, step=10)

residential_assets_value = st.number_input("Enter Residential Assets Value", min_value=0, max_value=50000000, value=5000000, step=100000)

commercial_assets_value = st.number_input("Enter Commercial Assets Value", min_value=0, max_value=50000000, value=2000000, step=100000)

luxury_assets_value = st.number_input("Enter Luxury Assets Value", min_value=0, max_value=50000000, value=2000000, step=100000)

bank_asset_value = st.number_input("Enter Bank Asset Value", min_value=0, max_value=50000000, value=3000000, step=100000)

total_assets = residential_assets_value + commercial_assets_value + luxury_assets_value + bank_asset_value

loan_to_income = loan_amount / income_annum if income_annum > 0 else 0

loan_to_assets = loan_amount / max(total_assets, 1)

if cibil_score <= 549:
    cibil_band = "poor"
elif cibil_score <= 649:
    cibil_band = "fair"
elif cibil_score <= 749:
    cibil_band = "good"
else:
    cibil_band = "excellent"

st.divider()

predict_button = st.button("Predict")
if predict_button:
    input_data = {column: 0 for column in feature_columns}
    input_data["no_of_dependents"] = no_of_dependents
    input_data["income_annum"] = income_annum
    input_data["loan_amount"] = loan_amount
    input_data["loan_term"] = loan_term
    input_data["cibil_score"] = cibil_score
    input_data["total_assets"] = total_assets
    input_data["loan_to_income"] = loan_to_income
    input_data["loan_to_assets"] = loan_to_assets
    input_data["education_not graduate"] = int(education == "not graduate")
    input_data["self_employed_yes"] = int(self_employed == "yes")
    if "cibil_band_" + cibil_band in input_data:
        input_data["cibil_band_" + cibil_band] = 1

    input_df = pd.DataFrame([input_data])[feature_columns]
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    if prediction[0] == 1:
        st.success("✅ **LOAN APPROVED**")
    else:
        st.error("❌ **LOAN REJECTED**")

    st.write(f"**Probability of Rejection:** {probability[0][0]*100:.2f}%")
    st.write(f"**Probability of Approval:** {probability[0][1]*100:.2f}%")

else:
    st.info("Enter the applicant details above and click **Predict**.")