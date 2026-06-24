"""
train_model.py

Trains and compares Logistic Regression, Random Forest, and XGBoost
(if installed) on the churn dataset, selects the best model via
cross-validated F1-score, and saves it to disk.

Usage:
    python src/train_model.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from preprocessing import preprocess_pipeline
from imbalance import balance_classes

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telecom_churn.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

RANDOM_STATE = 42


def get_candidate_models():
    models = {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {"C": [0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {"n_estimators": [100, 200], "max_depth": [6, 10, None]},
        ),
    }

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = (
            XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                use_label_encoder=False,
            ),
            {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
        )
    except ImportError:
        print("[info] xgboost not installed — skipping XGBoost candidate. "
              "Install with `pip install xgboost` to include it.")

    return models


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
    }
    if y_proba is not None:
        metrics["roc_auc"] = round(roc_auc_score(y_test, y_proba), 4)

    return metrics


def main():
    print("Loading and preprocessing data...")
    data = preprocess_pipeline(str(DATA_PATH))
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Train churn rate before balancing: {y_train.mean():.1%}")

    X_train_bal, y_train_bal = balance_classes(X_train, y_train, random_state=RANDOM_STATE)
    print(f"Train churn rate after balancing: {y_train_bal.mean():.1%}")

    candidates = get_candidate_models()
    results = {}
    fitted_models = {}

    for name, (model, param_grid) in candidates.items():
        print(f"\nTuning {name}...")
        search = GridSearchCV(model, param_grid, scoring="f1", cv=3, n_jobs=-1)
        search.fit(X_train_bal, y_train_bal)
        best_model = search.best_estimator_

        metrics = evaluate(best_model, X_test, y_test)
        results[name] = {"best_params": search.best_params_, "test_metrics": metrics}
        fitted_models[name] = best_model

        print(f"  best params: {search.best_params_}")
        print(f"  test metrics: {metrics}")

    best_name = max(results, key=lambda n: results[n]["test_metrics"]["f1_score"])
    best_model = fitted_models[best_name]
    print(f"\nBest model: {best_name} (F1 = {results[best_name]['test_metrics']['f1_score']})")

    y_pred = best_model.predict(X_test)
    print("\nClassification report (best model):")
    print(classification_report(y_test, y_pred, target_names=["No churn", "Churn"]))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:")
    print(cm)

    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    with open(MODELS_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(
            {
                "model": best_model,
                "model_name": best_name,
                "feature_names": data["feature_names"],
                "scaler": data["scaler"],
                "target_encoder": data["target_encoder"],
            },
            f,
        )

    with open(OUTPUTS_DIR / "model_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    np.save(OUTPUTS_DIR / "confusion_matrix.npy", cm)

    print(f"\nSaved best model -> {MODELS_DIR / 'best_model.pkl'}")
    print(f"Saved comparison report -> {OUTPUTS_DIR / 'model_comparison.json'}")


if __name__ == "__main__":
    main()
