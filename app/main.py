from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import FailurePrediction, MachineReading
from src.data import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "model.joblib"

app = FastAPI(
    title="ForgeGuard API",
    description="Machine-failure risk prediction benchmark.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run 'python -m src.data' and 'python -m src.train' first."
        )
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.post("/predict", response_model=FailurePrediction)
def predict(reading: MachineReading):
    try:
        artifact = load_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    row = pd.DataFrame([{
        "Type": reading.machine_type,
        "Air temperature [K]": reading.air_temperature_k,
        "Process temperature [K]": reading.process_temperature_k,
        "Rotational speed [rpm]": reading.rotational_speed_rpm,
        "Torque [Nm]": reading.torque_nm,
        "Tool wear [min]": reading.tool_wear_min,
    }], columns=FEATURE_COLUMNS)

    probability = float(artifact["pipeline"].predict_proba(row)[0, 1])
    threshold = float(artifact["threshold"])
    prediction = int(probability >= threshold)

    if probability >= 0.60:
        risk = "high"
    elif probability >= 0.25:
        risk = "medium"
    else:
        risk = "low"

    return FailurePrediction(
        failure_probability=round(probability, 4),
        threshold=round(threshold, 4),
        prediction=prediction,
        risk_level=risk,
        model_version=artifact["model_version"],
        model_name=artifact["model_name"],
    )
