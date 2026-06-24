"""
imbalance.py

Handles class imbalance in the training set.

Tries to use imbalanced-learn's SMOTE if it's installed (recommended —
`pip install imbalanced-learn`). Falls back to a small dependency-free
SMOTE implementation if the package isn't available, so this project
runs out of the box with just numpy/pandas/sklearn.
"""

import numpy as np
import pandas as pd


def _manual_smote(X: pd.DataFrame, y: np.ndarray, k: int = 5, random_state: int = 42):
    """Minimal SMOTE implementation: synthesizes minority-class samples
    by interpolating between each minority point and one of its k
    nearest minority-class neighbors.
    """
    rng = np.random.default_rng(random_state)

    X_arr = X.to_numpy(dtype=float)
    classes, counts = np.unique(y, return_counts=True)
    minority_class = classes[np.argmin(counts)]
    majority_count = counts.max()
    minority_count = counts.min()
    n_to_generate = majority_count - minority_count

    minority_idx = np.where(y == minority_class)[0]
    minority_points = X_arr[minority_idx]

    # nearest neighbors among minority points only
    from sklearn.neighbors import NearestNeighbors

    k_eff = min(k, len(minority_points) - 1) if len(minority_points) > 1 else 1
    nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(minority_points)
    _, neighbor_idx = nn.kneighbors(minority_points)

    synthetic = []
    for _ in range(n_to_generate):
        i = rng.integers(0, len(minority_points))
        neighbor_choices = neighbor_idx[i][1:]  # exclude self
        if len(neighbor_choices) == 0:
            j = i
        else:
            j = rng.choice(neighbor_choices)
        gap = rng.uniform(0, 1)
        new_point = minority_points[i] + gap * (minority_points[j] - minority_points[i])
        synthetic.append(new_point)

    synthetic = np.array(synthetic)
    X_resampled = np.vstack([X_arr, synthetic])
    y_resampled = np.concatenate([y, np.full(len(synthetic), minority_class)])

    X_resampled_df = pd.DataFrame(X_resampled, columns=X.columns)
    return X_resampled_df, y_resampled


def balance_classes(X: pd.DataFrame, y: np.ndarray, random_state: int = 42):
    """Balances the training set. Returns (X_balanced, y_balanced)."""
    try:
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(random_state=random_state)
        X_res, y_res = smote.fit_resample(X, y)
        return X_res, y_res
    except ImportError:
        print(
            "[info] imbalanced-learn not installed — using built-in "
            "SMOTE implementation in src/imbalance.py instead. "
            "Install with `pip install imbalanced-learn` for the "
            "official, more optimized version."
        )
        return _manual_smote(X, y, random_state=random_state)
