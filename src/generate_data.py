"""
generate_data.py

Generates a synthetic but realistic telecom customer churn dataset.

Why synthetic data: this project is built to demonstrate the modeling
pipeline end-to-end. The original IBM Telco Customer Churn dataset
(the public dataset this project is modeled after) is freely available
on Kaggle if you'd like to swap in real data — see README for the link.
This script lets the whole pipeline run standalone with no downloads.

Usage:
    python src/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
N_CUSTOMERS = 5000

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "telecom_churn.csv"


def generate_dataset(n=N_CUSTOMERS, seed=RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{i:05d}" for i in range(1, n + 1)]

    tenure_months = rng.integers(0, 73, size=n)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n, p=[0.35, 0.45, 0.20]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n,
        p=[0.35, 0.20, 0.22, 0.23],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n, p=[0.6, 0.4])
    tech_support = rng.choice(["Yes", "No"], size=n, p=[0.4, 0.6])
    online_security = rng.choice(["Yes", "No"], size=n, p=[0.38, 0.62])
    senior_citizen = rng.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n, p=[0.3, 0.7])

    base_charge = rng.normal(65, 18, size=n).clip(18, 120)
    fiber_premium = np.where(internet_service == "Fiber optic", rng.normal(20, 5, size=n), 0)
    monthly_charges = (base_charge + fiber_premium).round(2)
    total_charges = (monthly_charges * tenure_months * rng.uniform(0.95, 1.05, size=n)).round(2)

    num_support_calls = rng.poisson(1.2, size=n)

    # ---- Churn probability model -------------------------------------
    # Built to mimic well-known real-world churn drivers:
    # short tenure, month-to-month contracts, fiber+no tech support,
    # electronic check payment, and frequent support calls all raise risk.
    logit = (
        -1.6
        - 0.045 * tenure_months
        + np.where(contract == "Month-to-month", 1.3, 0.0)
        + np.where(contract == "One year", 0.3, 0.0)
        + np.where(internet_service == "Fiber optic", 0.5, 0.0)
        + np.where(tech_support == "No", 0.45, 0.0)
        + np.where(online_security == "No", 0.35, 0.0)
        + np.where(payment_method == "Electronic check", 0.4, 0.0)
        + 0.18 * num_support_calls
        + 0.01 * (monthly_charges - 65)
        + np.where(senior_citizen == 1, 0.25, 0.0)
        - np.where(partner == "Yes", 0.2, 0.0)
        - np.where(dependents == "Yes", 0.15, 0.0)
        + rng.normal(0, 0.5, size=n)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = (rng.uniform(size=n) < churn_prob).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure_months,
            "contract": contract,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_support_calls": num_support_calls,
            "churn": churn_label,
        }
    )
    return df


def main():
    df = generate_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    churn_rate = (df["churn"] == "Yes").mean()
    print(f"Generated {len(df)} rows -> {OUTPUT_PATH}")
    print(f"Churn rate: {churn_rate:.1%}")


if __name__ == "__main__":
    main()
