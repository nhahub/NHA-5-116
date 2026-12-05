# AI-Powered Predictive Maintenance for Industrial Equipment (AI4I 2020)

**Digital Egypt Pioneers Initiative (DEPI) — AWS Academy Graduation Project**  
**Group Code:** `NHA-5-116`  
**Supervisor:** Dr. Maha Sabry  

---

## Project Overview
Unexpected equipment failures cause severe unplanned downtime and financial losses in industrial plants. This project delivers an end-to-end **AWS Cloud & Explainable Machine Learning** pipeline trained on the **AI4I 2020 Predictive Maintenance Dataset** (`10,000` sensor records) to predict equipment failures before they occur and explain the root-cause sensor drivers using **SHAP**.

### Key Features
- **Physics-Based Feature Engineering:** Derives `temp_diff_K`, `angular_vel_rad_s`, `mechanical_power_W`, `wear_torque_strain`, and `thermal_stress_ratio` without target leakage.
- **Imbalance-Aware Modeling:** Stratified train/test splitting and a class-balanced Random Forest pipeline (`StandardScaler` + `OneHotEncoder` + `RandomForestClassifier`).
- **Explainable AI (SHAP):** `TreeExplainer` provides global feature importance and per-request root-cause sensor attribution.
- **FastAPI REST Microservice:** Sub-second inference endpoints (`/health`, `/predict`, `/explain`) with strict Pydantic input validation.
- **AWS Cloud Architecture:** Integrates **Amazon S3** (`src/aws_s3.py`), **AWS Glue & Athena**, **Amazon SageMaker**, and **Amazon CloudWatch**.

---

## Verified Model Performance (Test Set, n = 2,000)

| Metric | Target KPI | Achieved Score |
| :--- | :---: | :---: |
| **Precision (Failure Class)** | ≥ 70.00% | **97.32%** |
| **Recall (Failure Class)** | ≥ 80.00% | **89.44%** |
| **F1-Score (Failure Class)** | ≥ 75.00% | **93.21%** |
| **ROC-AUC** | ≥ 95.00% | **99.33%** |
| **PR-AUC** | Reported | **98.77%** |
| **Overall Accuracy** | Secondary | **96.55%** |

---

## Repository Structure

```text
NHA-5-116/
├── app/
│   └── app.py                     # FastAPI REST endpoints (/health, /predict, /explain)
├── src/
│   ├── train.py                   # Feature engineering, preprocessing & Random Forest training
│   ├── predict.py                 # Single & batch inference engine (AI4IPredictor)
│   ├── explain.py                 # SHAP TreeExplainer root-cause attribution (AI4IExplainer)
│   └── aws_s3.py                  # Amazon S3 upload/download helper script
├── data/
│   └── ai4i2020.csv               # AI4I 2020 Predictive Maintenance dataset (10,000 records)
├── models/
│   └── metrics.json               # Logged evaluation metrics & confusion matrix
├── Project_Documentation.docx     # Complete DEPI technical & architectural report
├── Presentation.pptx              # Final project defense & overview slide deck
├── Infographic.png                # 16:9 executive roadmap infographic
├── requirements.txt               # Python environment dependencies
└── README.md                      # Project setup, API & cloud execution guide
```

---

## Quick Start & Local Execution

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model & Log Metrics:**
   ```bash
   python src/train.py
   ```

3. **Run SHAP Explainability Analysis:**
   ```bash
   python src/explain.py
   ```

4. **Launch the FastAPI Server:**
   ```bash
   python -m uvicorn app.app:app --reload
   ```
   Open interactive Swagger UI at: `http://127.0.0.1:8000/docs`

### Sample API Request (`POST /predict`)
```json
{
  "Type": "L",
  "Air temperature [K]": 298.1,
  "Process temperature [K]": 308.6,
  "Rotational speed [rpm]": 1551,
  "Torque [Nm]": 42.8,
  "Tool wear [min]": 10
}
```

---

## AWS S3 Synchronization
```bash
# Upload raw dataset to Amazon S3
python src/aws_s3.py --action upload --bucket <your-s3-bucket> --s3-key raw/ai4i2020.csv --local-path data/ai4i2020.csv

# Upload trained model artifact to Amazon S3
python src/aws_s3.py --action upload --bucket <your-s3-bucket> --s3-key models/ai4i_rf_pipeline.joblib --local-path models/ai4i_rf_pipeline.joblib
```

---

## Team Members (`NHA-5-116`)
- **Omar Mohamed Salaheldin** — Project Manager & Documentation Lead
- **Mohamed Essam Fahmy Amer** — Data Engineer (Amazon S3, AWS Glue, Amazon Athena)
- **Mohamed Mamdouh Ahmed Mohamed** — Machine Learning Engineer (Modeling, Training & Class Balancing)
- **Yasmine Mohamed Emam Mohamed** — Data Analyst (EDA, Feature Engineering & SHAP Explainability)
- **Abdelrahman Alaaeldin Mohamed** — Deployment & API Engineer (SageMaker Endpoint & FastAPI)
- **Salma Sherif Abdelmoniem** — QA, Monitoring & Evaluation Engineer (Amazon CloudWatch & Testing)
