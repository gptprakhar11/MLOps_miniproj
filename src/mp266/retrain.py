"""Model retraining, 15% promotion evaluation, and holdout prediction module.

Model Lead: Aman Bhandari (S24CSEU1002)
Role: Model Lead (Model Retraining, MLflow Champion Registry, & Holdout Predictions)
Problem: MP266 - Cold Storage Spoilage (Surat)
"""

import hashlib
import logging
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from src.mp266.train import (
    CATEGORICAL_FEATURES,
    EXPERIMENT_NAME,
    NUMERIC_FEATURES,
    REGISTERED_MODEL_NAME,
    TARGET,
    TRACKING_URI,
    build_preprocessor,
)

logger = logging.getLogger(__name__)


def retrain_v2_model(train_clean: pd.DataFrame, later_df: pd.DataFrame, v1_model):
    """Sort later.csv by date, retrain v2 on train + 70% later, evaluate on last 30%."""
    later_sorted = later_df.sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * 0.7)

    later_train = later_sorted.iloc[:split_idx]
    later_check = later_sorted.iloc[split_idx:]

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = pd.concat([train_clean[features], later_train[features]], ignore_index=True)
    y_train = pd.concat([train_clean[TARGET], later_train[TARGET]], ignore_index=True)

    X_check = later_check[features]
    y_check = later_check[TARGET]

    v1_preds = v1_model.predict(X_check)
    mae_v1 = float(np.round(mean_absolute_error(y_check, v1_preds), 4))

    v2_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", Ridge(alpha=1.0)),
    ])
    v2_pipeline.fit(X_train, y_train)

    v2_preds = v2_pipeline.predict(X_check)
    mae_v2 = float(np.round(mean_absolute_error(y_check, v2_preds), 4))

    improvement = (mae_v1 - mae_v2) / mae_v1
    decision = "promote" if improvement >= 0.15 else "keep"

    return v2_pipeline, mae_v1, mae_v2, decision


def log_and_register_v2(v2_pipeline, mae_v1: float, mae_v2: float, decision: str):
    """Log retrained v2 model in MLflow and set champion alias."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    later_hash = hashlib.sha256(Path("data/raw/later.csv").read_bytes()).hexdigest()

    with mlflow.start_run(run_name="ridge_v2_retrained") as run:
        mlflow.log_param("data_sha256_later", later_hash)
        mlflow.log_param("model_type", "Ridge")
        mlflow.log_param("alpha", 1.0)
        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("mae_v2_on_check", mae_v2)
        mlflow.log_metric("mae", mae_v2)
        mlflow.log_param("promotion_decision", decision)

        mlflow.sklearn.log_model(
            v2_pipeline,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            serialization_format="cloudpickle",
        )
        run_id = run.info.run_id

    client = MlflowClient(tracking_uri=TRACKING_URI)
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    latest_version = max(int(v.version) for v in versions)

    if decision == "promote":
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", str(latest_version))
        joblib.dump(v2_pipeline, "models/model.joblib")
        champion_version = latest_version
    else:
        champion_version = 1

    return run_id, champion_version


def generate_holdout_predictions(champion_model, holdout_path: str = "data/raw/holdout_features.csv"):
    """Predict spoilage_pct on holdout_features.csv and save predictions."""
    df_holdout = pd.read_csv(holdout_path)
    preds = champion_model.predict(df_holdout)

    pred_dir = Path("predictions")
    pred_dir.mkdir(exist_ok=True)
    out_path = pred_dir / "holdout_predictions.csv"

    pred_df = pd.DataFrame({
        "record_id": df_holdout["record_id"],
        "prediction": np.round(preds, 4),
    })
    pred_df.to_csv(out_path, index=False)
    return out_path
