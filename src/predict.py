import os
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "ai4i_rf_pipeline.joblib"
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply identical feature engineering used during AI4I 2020 training."""
    out = df.copy()
    out["temp_diff_K"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["angular_vel_rad_s"] = 2 * np.pi * out["Rotational speed [rpm]"] / 60.0
    out["mechanical_power_W"] = out["Torque [Nm]"] * out["angular_vel_rad_s"]
    out["wear_torque_strain"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    out["thermal_stress_ratio"] = out["temp_diff_K"] / (out["Rotational speed [rpm]"] + 1.0)
    return out


class AI4IPredictor:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, threshold: float = 0.5) -> None:
        self.model_path = model_path
        self.threshold = threshold
        self.pipeline = joblib.load(model_path)

    def predict_single(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        row = pd.DataFrame([payload])
        features = engineer_features(row)
        prob = float(self.pipeline.predict_proba(features)[:, 1][0])
        pred = int(prob >= self.threshold)
        return {
            "machine_failure": pred,
            "failure_probability": round(prob, 4),
            "risk_level": "High Risk" if pred == 1 else "Normal",
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        features = engineer_features(df)
        probs = self.pipeline.predict_proba(features)[:, 1]
        preds = (probs >= self.threshold).astype(int)
        result = df.copy()
        result["failure_probability"] = np.round(probs, 4)
        result["predicted_failure"] = preds
        result["risk_level"] = np.where(preds == 1, "High Risk", "Normal")
        return result
