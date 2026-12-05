import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific predictive maintenance features for AI4I 2020."""
    out = df.copy()
    out["temp_diff_K"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["angular_vel_rad_s"] = 2 * np.pi * out["Rotational speed [rpm]"] / 60.0
    out["mechanical_power_W"] = out["Torque [Nm]"] * out["angular_vel_rad_s"]
    out["wear_torque_strain"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    out["thermal_stress_ratio"] = out["temp_diff_K"] / (out["Rotational speed [rpm]"] + 1.0)
    return out


def main(data_path: str = "data/ai4i2020.csv", output_dir: str = "models") -> None:
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(data_path)

    feature_cols = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    target_col = "Machine failure"

    X = engineer_features(df[feature_cols])
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "temp_diff_K",
        "angular_vel_rad_s",
        "mechanical_power_W",
        "wear_torque_strain",
        "thermal_stress_ratio",
    ]
    cat_cols = ["Type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "precision_failure": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall_failure": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_failure": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    joblib.dump(pipeline, os.path.join(output_dir, "ai4i_rf_pipeline.joblib"))
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete. Metrics:")
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()
