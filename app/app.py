from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.explain import AI4IExplainer
from src.predict import AI4IPredictor

app = FastAPI(
    title="AI4I 2020 Predictive Maintenance API",
    description="Predicts industrial machine failure risk and explains top sensor drivers.",
    version="1.1.0",
)

predictor = AI4IPredictor()
explainer = AI4IExplainer()


class SensorReading(BaseModel):
    product_type: str = Field(..., alias="Type", pattern="^(L|M|H)$", description="Product quality variant: L, M, or H")
    air_temp_k: float = Field(..., alias="Air temperature [K]", gt=250.0, lt=350.0)
    process_temp_k: float = Field(..., alias="Process temperature [K]", gt=250.0, lt=360.0)
    rotational_speed_rpm: int = Field(..., alias="Rotational speed [rpm]", gt=500, lt=5000)
    torque_nm: float = Field(..., alias="Torque [Nm]", gt=0.0, lt=150.0)
    tool_wear_min: int = Field(..., alias="Tool wear [min]", ge=0, le=500)

    class Config:
        populate_by_name = True


@app.get("/health")
def health_check():
    return {"status": "ok", "dataset": "AI4I 2020"}


@app.post("/predict")
def predict_failure(reading: SensorReading):
    try:
        payload = reading.model_dump(by_alias=True)
        return predictor.predict_single(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/explain")
def explain_prediction(reading: SensorReading):
    try:
        payload = reading.model_dump(by_alias=True)
        return explainer.explain_instance(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
