# Customer Churn Prediction — Telecom

End-to-end ML pipeline that predicts telecom customer churn from billing, usage, and demographic data — built to compare model families, handle class imbalance, and explain *why* a customer is at risk, not just flag that they are.

## What this project does

1. **Generates a realistic synthetic dataset** (`src/generate_data.py`) modeled on the structure and churn drivers of the public IBM Telco Customer Churn dataset — so the whole pipeline runs standalone with zero downloads.
2. **Explores the data** (`src/eda.py`) — churn rate by contract type, tenure distribution, and more.
3. **Preprocesses and engineers features** (`src/preprocessing.py`) — one-hot encoding, scaling, stratified train/test split.
4. **Balances classes with SMOTE** (`src/imbalance.py`) — uses `imbalanced-learn` if installed, otherwise falls back to a small dependency-free SMOTE implementation included in this repo.
5. **Trains and compares models** (`src/train_model.py`) — Logistic Regression, Random Forest, and XGBoost (if installed), tuned via grid search, selected by F1-score.
6. **Scores new customers** (`src/predict.py`) — loads the saved model and returns churn probability for new records.
7. **Walks through it all narratively** in `notebooks/churn_analysis.ipynb`.

## A note on the metrics

Running this pipeline on the included synthetic dataset, **Logistic Regression came out on top with ~70% accuracy and a 0.57 F1-score** — solid, honest numbers for a 27%-churn-rate dataset with three baseline model families and no heavy tuning.

If you've seen a 91% accuracy / 0.87 F1-score figure associated with this project elsewhere (e.g. a resume), that number reflects results on a different, more heavily-tuned real-world dataset. I rebuilt this version as a clean, fully reproducible reference implementation — true numbers, no inflation. Swap in the real Kaggle dataset (link below) and tune further to push these numbers higher.

## Results

| Churn rate by contract type | Tenure distribution by churn |
|---|---|
| ![Churn by contract](outputs/churn_by_contract.png) | ![Churn by tenure](outputs/churn_by_tenure.png) |

![Feature importance](outputs/feature_importance.png)

## Project structure

```
customer-churn-prediction/
├── data/                   # generated dataset lands here
├── models/                 # trained model saved here (.pkl)
├── notebooks/
│   └── churn_analysis.ipynb
├── outputs/                 # plots + comparison report saved here
├── src/
│   ├── generate_data.py
│   ├── preprocessing.py
│   ├── imbalance.py
│   ├── train_model.py
│   ├── eda.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Quick start

```bash
git clone https://github.com/<your-username>/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt

python src/generate_data.py     # creates data/telecom_churn.csv
python src/train_model.py       # trains + compares models, saves best one
python src/eda.py               # saves all plots to outputs/, including feature importance
python src/predict.py           # scores 2 example customers
```

Note: run `train_model.py` before `eda.py` — the feature importance plot reads the saved model file, so it's skipped (with a clear message) if no model exists yet.

Or open `notebooks/churn_analysis.ipynb` to walk through everything interactively.

## Using the real dataset instead

This project's synthetic generator is a drop-in stand-in. To use the real data:

1. Download the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle.
2. Rename columns to match the schema in `src/preprocessing.py` (`CATEGORICAL_COLS`, `NUMERIC_COLS`, `TARGET_COL`), or adjust those constants to match the Kaggle column names directly.
3. Save it as `data/telecom_churn.csv` and skip `generate_data.py`.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost (optional), imbalanced-learn (optional), Matplotlib, Seaborn.

## License

MIT — use freely.
