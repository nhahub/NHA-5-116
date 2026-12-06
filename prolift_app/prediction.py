import os
import json
import joblib
import numpy as np
import pandas as pd

from functools import lru_cache
from xgboost import XGBRegressor, XGBClassifier


from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"

DATASETS = ["FD001", "FD002", "FD003", "FD004"]

LOCAL_DIR = os.path.join(
    ROOT,
    "model_artifacts"
)

COLUMNS = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

ARTIFACTS = [
    "regression_model.json",
    "classification_model.json",
    "scaler.pkl",
    "features.json",
    "metadata.json"
]




@lru_cache(maxsize=4)
def load_models(dataset_id):

    if dataset_id not in DATASETS:
        raise ValueError("Invalid dataset")

    folder = os.path.join(LOCAL_DIR, dataset_id)

    for filename in ARTIFACTS:
        if not os.path.isfile(os.path.join(folder, filename)):
            raise FileNotFoundError(f"Missing model artifact: {dataset_id}/{filename}")

    # Load regression model
    regression = XGBRegressor()

    regression.load_model(
        os.path.join(folder, "regression_model.json")
    )

    # Load classification model
    classification = XGBClassifier()

    classification.load_model(
        os.path.join(folder, "classification_model.json")
    )

    # Load scaler
    scaler = joblib.load(
        os.path.join(folder, "scaler.pkl")
    )

    # Load features
    with open(os.path.join(folder, "features.json")) as f:
        features = json.load(f)

    # Load metadata
    with open(os.path.join(folder, "metadata.json")) as f:
        metadata = json.load(f)

    return {
        "regression": regression,
        "classification": classification,
        "scaler": scaler,
        "features": features,
        "metadata": metadata
    }


def predict_engine_health(dataset_id, input_data):

    artifacts = load_models(dataset_id)

    input_data = input_data.copy()

    required = artifacts["features"]

    missing = [
        col for col in required
        if col not in input_data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if input_data.empty:
        raise ValueError("Input data is empty")

    X = input_data[required].apply(
        pd.to_numeric, errors="raise"
    )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid or missing sensor values")

    # Apply preprocessing
    X_scaled = artifacts["scaler"].transform(X)

    # Predict RUL
    rul = artifacts["regression"].predict(X_scaled)

    rul = np.maximum(rul, 0)

    # Predict health status
    health = artifacts["classification"].predict(
        X_scaled
    )

    probabilities = artifacts[
        "classification"
    ].predict_proba(X_scaled)

    labels = artifacts["metadata"][
        "classification_labels"
    ]

    results = pd.DataFrame({

        "Predicted_RUL": rul.astype(float).round(2),

        "Health_Status": [
            labels[str(int(value))]
            for value in health
        ],

        "Confidence": (
            probabilities.max(axis=1) * 100
        ).astype(float).round(2)
    })

    if "unit_id" in input_data.columns:

        results.insert(
            0,
            "Engine_ID",
            input_data["unit_id"].values
        )

    return results