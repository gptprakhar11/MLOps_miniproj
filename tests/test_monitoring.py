"""Unit tests for Stage 4 data drift monitoring and PSI calculation.

Data Lead: Aditya Raj (S24CSEU1001)
"""

import numpy as np
import pandas as pd
from src.mp266.drift import compute_psi, compute_feature_drift, NUMERIC_FEATURES


def test_compute_psi_identical_distributions():
    """Verify PSI is near zero for identical distributions."""
    data = np.random.normal(50, 10, 1000)
    psi = compute_psi(data, data, num_bins=10)
    assert psi < 0.01


def test_compute_psi_shifted_distribution():
    """Verify PSI detects significant shift when distribution moves."""
    baseline = np.random.normal(5, 1, 1000)
    shifted = np.random.normal(10, 1, 300)
    psi = compute_psi(baseline, shifted, num_bins=10)
    assert psi > 0.25


def test_compute_feature_drift_identifies_most_drifted():
    """Verify compute_feature_drift detects temp_set_c shift."""
    np.random.seed(42)
    train_df = pd.DataFrame({
        "storage_days": np.random.uniform(10, 100, 100),
        "temp_set_c": np.random.normal(5, 1, 100),
        "humidity_pct": np.random.uniform(70, 95, 100),
        "power_cuts_hours": np.random.uniform(0, 10, 100),
        "bag_weight_kg": np.random.normal(50, 5, 100),
        "door_openings_per_day": np.random.uniform(5, 30, 100),
    })
    later_df = train_df.copy()
    later_df["temp_set_c"] = np.random.normal(12, 1, 100)

    psi_dict, most_drifted = compute_feature_drift(train_df, later_df)
    assert len(psi_dict) == len(NUMERIC_FEATURES)
    assert most_drifted == "temp_set_c"
    assert psi_dict["temp_set_c"] > 1.0
