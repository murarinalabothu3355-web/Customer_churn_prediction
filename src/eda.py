"""
eda.py

Exploratory data analysis: churn rate breakdowns and feature importance
visualization. Saves all plots to outputs/.

Usage:
    python src/eda.py
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render to file, no display needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telecom_churn.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

sns.set_theme(style="whitegrid")


def plot_churn_by_contract(df: pd.DataFrame):
    rate = df.groupby("contract")["churn"].apply(lambda s: (s == "Yes").mean()).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=rate.index, y=rate.values, ax=ax, color="#3B6D11")
    ax.set_ylabel("Churn rate")
    ax.set_xlabel("Contract type")
    ax.set_title("Churn rate by contract type")
    for i, v in enumerate(rate.values):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "churn_by_contract.png", dpi=150)
    plt.close(fig)


def plot_churn_by_tenure(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(
        data=df, x="tenure_months", hue="churn", multiple="stack", bins=24, ax=ax,
        palette={"Yes": "#A32D2D", "No": "#185FA5"},
    )
    ax.set_xlabel("Tenure (months)")
    ax.set_title("Tenure distribution by churn status")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "churn_by_tenure.png", dpi=150)
    plt.close(fig)


def plot_feature_importance():
    model_path = MODELS_DIR / "best_model.pkl"
    if not model_path.exists():
        print("[skip] no trained model found — run train_model.py first.")
        return

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    model = bundle["model"]
    feature_names = bundle["feature_names"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = abs(model.coef_[0])
    else:
        print("[skip] model type has no importance/coef attribute.")
        return

    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=imp_df, x="importance", y="feature", ax=ax, color="#534AB7")
    ax.set_title(f"Top 10 feature importances ({bundle['model_name']})")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def main():
    OUTPUTS_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print("Generating churn-by-contract plot...")
    plot_churn_by_contract(df)

    print("Generating churn-by-tenure plot...")
    plot_churn_by_tenure(df)

    print("Generating feature importance plot...")
    plot_feature_importance()

    print(f"\nAll plots saved to {OUTPUTS_DIR}/")


if __name__ == "__main__":
    main()
