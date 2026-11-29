"""Data drift and Population Stability Index (PSI) calculation module.

Data Lead: Aditya Raj (S24CSEU1001)
Role: Data Lead (Data Drift Analysis & Feature Monitoring)
Problem: MP266 - Cold Storage Spoilage (Surat)
"""

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "storage_days",
    "temp_set_c",
    "humidity_pct",
    "power_cuts_hours",
    "bag_weight_kg",
    "door_openings_per_day",
]


def compute_psi(expected: np.ndarray, actual: np.ndarray, num_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using 10 quantile bins."""
    quantiles = np.linspace(0, 100, num_bins + 1)
    bins = np.percentile(expected, quantiles)
    bins[0] = -np.inf
    bins[-1] = np.inf
    bins = np.unique(bins)

    exp_counts, _ = np.histogram(expected, bins=bins)
    act_counts, _ = np.histogram(actual, bins=bins)

    exp_pct = exp_counts / len(expected)
    act_pct = act_counts / len(actual)

    # Avoid zero division with small epsilon
    eps = 1e-4
    exp_pct = np.where(exp_pct == 0, eps, exp_pct)
    act_pct = np.where(act_pct == 0, eps, act_pct)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(np.round(psi, 4))


def compute_feature_drift(train_clean: pd.DataFrame, later_df: pd.DataFrame) -> tuple[dict, str]:
    """Compute PSI for all numeric features and identify the most drifted feature."""
    psi_dict = {}
    for col in NUMERIC_FEATURES:
        psi_dict[col] = compute_psi(train_clean[col].values, later_df[col].values, num_bins=10)

    most_drifted = max(psi_dict, key=psi_dict.get)
    return psi_dict, most_drifted
