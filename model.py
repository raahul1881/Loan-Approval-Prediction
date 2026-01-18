import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier


def train_model(csv_path="loan_approval_data.csv"):
    """Train a simple classifier and return (model, scaler, feature_names).

    The feature ordering matches the expectation in `app.py`:
    [Applicant_Income, Coapplicant_Income, Loan_Amount, Loan_Term,
     Credit_Score_sq, DTI_Ratio_sq]
    """
    df = pd.read_csv(csv_path)

    # Ensure columns exist
    required = [
        "Applicant_Income",
        "Coapplicant_Income",
        "Loan_Amount",
        "Loan_Term",
        "Credit_Score",
        "DTI_Ratio",
        "Loan_Approved",
    ]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    # Simple numeric imputation
    num_imp = SimpleImputer(strategy="mean")
    df[[
        "Applicant_Income",
        "Coapplicant_Income",
        "Loan_Amount",
        "Loan_Term",
        "Credit_Score",
        "DTI_Ratio",
    ]] = num_imp.fit_transform(
        df[[
            "Applicant_Income",
            "Coapplicant_Income",
            "Loan_Amount",
            "Loan_Term",
            "Credit_Score",
            "DTI_Ratio",
        ]]
    )

    # Create features expected by app.py
    df["Credit_Score_sq"] = df["Credit_Score"].astype(float) ** 2
    df["DTI_Ratio_sq"] = df["DTI_Ratio"].astype(float) ** 2

    feature_names = [
        "Applicant_Income",
        "Coapplicant_Income",
        "Loan_Amount",
        "Loan_Term",
        "Credit_Score_sq",
        "DTI_Ratio_sq",
    ]




    X = df[feature_names].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Encode target
    le = LabelEncoder()
    y = le.fit_transform(df["Loan_Approved"].astype(str))

    # Train a simple classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_scaled, y)

    return clf, scaler, feature_names
