# PROLIFT AI — Local Team Edition
Predictive maintenance for C-MAPSS FD001–FD004 using trained XGBoost regression and classification models. This copy runs inference using bundled files, without AWS credentials. The original AWS deployment is unchanged.

## Windows setup
Extract the ZIP, open CMD in the extracted PROLIFT-ML-Project folder, and use Python 3.12 or 3.13 (64-bit).

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r prolift_app\requirements.txt
python -m streamlit run prolift_app\app.py
```
Open http://localhost:8501. Select a dataset and Local Sample Data, or upload its matching 26-column CSV, then Run Prediction. Internet is required for initial package installation only. On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

## Contents
- datasets: 12 train/test/RUL CSV files.
- model_artifacts: four pairs of trained models, scalers, feature lists, metadata and evaluation CSVs.
- notebooks: local versions of preprocessing/training and prediction notebooks; saved cell outputs removed for privacy. Install JupyterLab, matplotlib and seaborn if running notebooks. Start JupyterLab from the project root. Training writes to retrained_artifacts, not the bundled models.
- prolift_app: dashboard, inference and dependencies. requirements_locked.txt records direct dependency constraints, not a complete reproducible lock.

## Verification and limitations
Local inference smoke test passed for FD001 (100 engines), FD002 (259), FD003 (100), FD004 (248). FD001 mean RUL 86.3948; health counts 67/20/13. Test environment had XGBoost 3.1.3 and scikit-learn 1.8.0; scaler version warnings were emitted. Requirements target the original scaler version 1.9.1 and deployed XGBoost 3.3.0. Exact dependency installation, browser UI and full notebook retraining were not tested here. Evaluation CSVs are the original exported results. This is an educational prototype, not a safety-critical maintenance decision system.
