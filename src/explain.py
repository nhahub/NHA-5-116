import json
import os
from typing import Any, Dict, List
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


class AI4IExplainer:
    """Explains predictions using SHAP TreeExplainer when installed, with clean fallback."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH) -> None:
        self.pipeline = joblib.load(model_path)
        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.classifier = self.pipeline.named_steps["classifier"]
        self.feature_names = self._get_feature_names()
        self._shap_explainer = None
        try:
            import shap  # type: ignore
            self._shap = shap
            self._shap_explainer = shap.TreeExplainer(self.classifier)
        except Exception:
            self._shap = None
            self._shap_explainer = None

    def _get_feature_names(self) -> List[str]:
        try:
            return list(self.preprocessor.get_feature_names_out())
        except Exception:
            return [f"feature_{i}" for i in range(self.classifier.n_features_in_)]

    def global_feature_importance(self, top_k: int = 10) -> List[Dict[str, Any]]:
        importances = getattr(self.classifier, "feature_importances_", None)
        if importances is None:
            return []
        idx = np.argsort(importances)[::-1][:top_k]
        return [
            {"feature": self.feature_names[i], "importance": round(float(importances[i]), 4)}
            for i in idx
        ]

    def explain_instance(self, payload: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        row = pd.DataFrame([payload])
        eng = engineer_features(row)
        transformed = self.preprocessor.transform(eng)
        prob = float(self.classifier.predict_proba(transformed)[:, 1][0])

        contributions: List[Dict[str, Any]] = []
        method = "tree_importance_weighted"

        if self._shap_explainer is not None:
            try:
                shap_vals = self._shap_explainer.shap_values(transformed)
                if isinstance(shap_vals, list):
                    sv = np.asarray(shap_vals[1])[0]
                else:
                    arr = np.asarray(shap_vals)
                    sv = arr[0, :, 1] if arr.ndim == 3 else arr[0]
                method = "shap_tree_explainer"
                order = np.argsort(np.abs(sv))[::-1][:top_k]
                for i in order:
                    contributions.append({
                        "feature": self.feature_names[i],
                        "shap_value": round(float(sv[i]), 4),
                        "impact": "increases_failure_risk" if sv[i] > 0 else "decreases_failure_risk",
                    })
            except Exception:
                pass

        if not contributions:
            importances = getattr(self.classifier, "feature_importances_", np.ones(transformed.shape[1]))
            signed_scores = transformed[0] * importances
            order = np.argsort(np.abs(signed_scores))[::-1][:top_k]
            for i in order:
                contributions.append({
                    "feature": self.feature_names[i],
                    "contribution_score": round(float(signed_scores[i]), 4),
                    "impact": "increases_failure_risk" if signed_scores[i] > 0 else "decreases_failure_risk",
                })

        return {
            "explanation_method": method,
            "failure_probability": round(prob, 4),
            "top_factors": contributions,
        }


if __name__ == "__main__":
    explainer = AI4IExplainer()
    sample = {
        "Type": "L",
        "Air temperature [K]": 298.5,
        "Process temperature [K]": 306.8,
        "Rotational speed [rpm]": 1320,
        "Torque [Nm]": 62.5,
        "Tool wear [min]": 215,
    }
    print(json.dumps(explainer.explain_instance(sample, top_k=5), indent=2))
