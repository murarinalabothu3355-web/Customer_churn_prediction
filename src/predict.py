"""
predict.py

Loads the trained model and scores new customer records for churn risk.

Usage:
    python src/predict.py
"""

import pickle
from pathlib import Path

import pandas as pd

from preprocessing import CATEGORICAL_COLS, NUMERIC_COLS

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def load_model_bundle():
    with open(MODELS_DIR / "best_model.pkl", "rb") as f:
        return pickle.load(f)


def predict_churn(new_customers: pd.DataFrame) -> pd.DataFrame:
    """Takes a dataframe of new customers (same raw columns as the
    training data, minus 'churn') and returns churn predictions with
    probability scores.
    """
    bundle = load_model_bundle()
    model = bundle["model"]
    feature_names = bundle["feature_names"]
    scaler = bundle["scaler"]
    target_encoder = bundle["target_encoder"]

    X = pd.get_dummies(new_customers, columns=CATEGORICAL_COLS, drop_first=True)

    # ensure all training-time columns exist, fill missing with 0
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_names]

    numeric_present = [c for c in NUMERIC_COLS if c in X.columns]
    X[numeric_present] = scaler.transform(X[numeric_present])

    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

    result = new_customers.copy()
    result["predicted_churn"] = target_encoder.inverse_transform(pred)
    if proba is not None:
        result["churn_probability"] = proba.round(3)

    return result


def main():
    # Example: score a few hand-crafted customer profiles
    sample_customers = pd.DataFrame(
        [
            {
                "customer_id": "DEMO-001",
                "senior_citizen": 0,
                "partner": "No",
                "dependents": "No",
                "tenure_months": 2,
                "contract": "Month-to-month",
                "internet_service": "Fiber optic",
                "online_security": "No",
                "tech_support": "No",
                "paperless_billing": "Yes",
                "payment_method": "Electronic check",
                "monthly_charges": 95.50,
                "total_charges": 191.00,
                "num_support_calls": 4,
            },
            {
                "customer_id": "DEMO-002",
                "senior_citizen": 0,
                "partner": "Yes",
                "dependents": "Yes",
                "tenure_months": 60,
                "contract": "Two year",
                "internet_service": "DSL",
                "online_security": "Yes",
                "tech_support": "Yes",
                "paperless_billing": "No",
                "payment_method": "Bank transfer",
                "monthly_charges": 55.20,
                "total_charges": 3312.00,
                "num_support_calls": 0,
            },
        ]
    )

    drop_cols = [c for c in ["customer_id"] if c in sample_customers.columns]
    features_only = sample_customers.drop(columns=drop_cols)

    result = predict_churn(features_only)
    result.insert(0, "customer_id", sample_customers["customer_id"])

    print(result[["customer_id", "tenure_months", "contract", "predicted_churn", "churn_probability"]])


if __name__ == "__main__":
    main()
