# Loan Approval Prediction

A small machine learning project that predicts whether a loan application is likely to be approved or rejected. It was built for the Artificial Intelligence Lab (CSC 411), and it ends in a Streamlit app where you can enter an applicant's details and see the prediction.

## What it does

Lenders get a lot of applications, and checking each one by hand is slow and can give inconsistent results. This project learns the approval pattern from past decisions. Given an applicant's income, loan amount, CIBIL score, assets and a few other details, it estimates how likely the loan is to be approved.

## Dataset

The project uses a public loan approval dataset from Kaggle (`loan_approval_dataset.csv`), with about 4,200 applicants and these columns:

- `no_of_dependents`, `education`, `self_employed`
- `income_annum`, `loan_amount`, `loan_term`, `cibil_score`
- `residential_assets_value`, `commercial_assets_value`, `luxury_assets_value`, `bank_asset_value`
- `loan_status` (the target: approved or rejected)

## Approach

1. **Cleaning:** trim column names and text, remove duplicates and invalid rows (for example, negative asset values or CIBIL scores outside 300–900), and cap extreme values using the IQR rule.
2. **Exploratory analysis:** class balance, distributions, approval rates by category, correlations, and how the main features separate approved from rejected applications.
3. **Feature engineering:** total assets, loan-to-income and loan-to-assets ratios, and CIBIL score bands.
4. **Preprocessing:** one-hot encoding for categories and standard scaling for numbers. The scaler is fitted on the training data only.
5. **Modelling:** Logistic Regression, Random Forest and XGBoost, each tuned with cross-validation (GridSearchCV or RandomizedSearchCV) using F1 score.
6. **Ensemble:** a stacking classifier that combines the three tuned models with a Logistic Regression meta-model.
7. **Evaluation:** accuracy, precision, recall, F1, confusion matrices and ROC curves on a held-out test set, with all four models compared on the same data.

## Project files

| File | Purpose |
|---|---|
| `loan_approval_dataset.csv` | Raw dataset |
| `Loan_Approval_Notebook.ipynb` | Full pipeline: cleaning, EDA, modelling and evaluation |
| `loan_stacking_model.joblib` | Trained stacking model |
| `scaler.joblib` | Fitted scaler used before prediction |
| `feature_columns.joblib` | Column order the model expects |
| `loan_app.py` | Streamlit app |
| `requirements.txt` | Package versions used for the project |
| `test_data.csv` | Sample applicants with true labels, for testing the app |

## Running the app locally

```bash
pip install -r requirements.txt
streamlit run loan_app.py
```

Then open the address Streamlit prints, usually `http://localhost:8501`.

## Using the app

Enter the applicant's details and click **Predict**. The app shows whether the loan is likely to be approved or rejected, along with the probability for each outcome. To test it, take rows from `test_data.csv` and compare the app's result with the `loan_status` column.

## Limitations

- This is a student project on one public dataset. It is not a real lending tool and should not be used to make actual lending decisions.
- The model learns from past decisions, so it can repeat any bias in those decisions.
- CIBIL score is very strongly linked to the outcome in this data, so the model leans heavily on it.

## Author

Hamza Hasan, BS Computer Science, Bahria University Karachi.
