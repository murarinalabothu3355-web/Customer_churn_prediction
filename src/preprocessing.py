"""
preprocessing.py

Feature engineering and preprocessing pipeline for the churn dataset.
Handles categorical encoding, scaling, and the train/test split.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

CATEGORICAL_COLS = [
    "partner",
    "dependents",
    "contract",
    "internet_service",
    "online_security",
    "tech_support",
    "paperless_billing",
    "payment_method",
]

NUMERIC_COLS = [
    "senior_citizen",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
]

TARGET_COL = "churn"
ID_COL = "customer_id"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def encode_features(df: pd.DataFrame, label_encoders: dict | None = None):
    """One-hot encode categoricals, label-encode the target.

    Returns the encoded feature dataframe, the target series, and the
    fitted label encoder for the target (useful for decoding predictions
    back to 'Yes'/'No' later).
    """
    df = df.copy()

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[TARGET_COL])  # No -> 0, Yes -> 1

    feature_df = df.drop(columns=[TARGET_COL, ID_COL])
    feature_df = pd.get_dummies(feature_df, columns=CATEGORICAL_COLS, drop_first=True)

    return feature_df, y, target_encoder


def split_and_scale(X: pd.DataFrame, y, test_size: float = 0.2, random_state: int = 42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    numeric_present = [c for c in NUMERIC_COLS if c in X_train.columns]

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numeric_present] = scaler.fit_transform(X_train[numeric_present])
    X_test_scaled[numeric_present] = scaler.transform(X_test[numeric_present])

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def preprocess_pipeline(csv_path: str):
    """Convenience wrapper: load -> encode -> split -> scale in one call."""
    df = load_data(csv_path)
    X, y, target_encoder = encode_features(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "target_encoder": target_encoder,
        "feature_names": list(X.columns),
    }
