"""FastAPI inference service with single-row and batch prediction."""
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Body, FastAPI, HTTPException

from app.schemas import FailurePrediction, MachineReading
from src.data import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "model.joblib"

app = FastAPI(
    title="ForgeGuard API",
    description="Predictive-maintenance benchmark inference API. Not for safety-critical use.",
    version="2.0.0",
)


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model is missing. Run: python -m src.data && python -m src.train")
    artifact = joblib.load(MODEL_PATH)
    required = {"pipeline", "threshold", "model_name", "model_version", "feature_columns"}
    if not required.issubset(artifact):
        raise RuntimeError("Model artifact is incomplete. Retrain the model.")
    if artifact["feature_columns"] != FEATURE_COLUMNS:
        raise RuntimeError("Model feature schema does not match this API version.")
    return artifact


def readings_to_frame(readings):
    return pd.DataFrame([{
        "Type": reading.machine_type,
        "Air temperature [K]": reading.air_temperature_k,
        "Process temperature [K]": reading.process_temperature_k,
        "Rotational speed [rpm]": reading.rotational_speed_rpm,
        "Torque [Nm]": reading.torque_nm,
        "Tool wear [min]": reading.tool_wear_min,
    } for reading in readings], columns=FEATURE_COLUMNS)


def format_prediction(probability, artifact):
    threshold = float(artifact["threshold"])
    prediction = int(probability >= threshold)
    if prediction:
        risk = "high"
    elif probability >= threshold * 0.5:
        risk = "medium"
    else:
        risk = "low"
    return FailurePrediction(
        failure_probability=round(float(probability), 4),
        threshold=round(threshold, 4),
        prediction=prediction,
        risk_level=risk,
        model_version=artifact["model_version"],
        model_name=artifact["model_name"],
    )


def get_artifact_or_503():
    try:
        return load_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {error}") from error


@app.get("/")
def root():
    return {"name": "ForgeGuard", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    """Liveness endpoint; does not load a potentially large model."""
    return {"status": "ok"}


@app.get("/ready")
def readiness():
    """Readiness endpoint; verifies the model can actually be loaded."""
    artifact = get_artifact_or_503()
    return {
        "status": "ready",
        "model_name": artifact["model_name"],
        "model_version": artifact["model_version"],
    }


@app.post("/predict", response_model=FailurePrediction)
def predict(reading: MachineReading):
    artifact = get_artifact_or_503()
    row = readings_to_frame([reading])
    probability = artifact["pipeline"].predict_proba(row)[0, 1]
    return format_prediction(probability, artifact)


@app.post("/predict/batch")
def predict_batch(
    readings: list[MachineReading] = Body(..., min_length=1, max_length=500)
):
    """Score up to 500 sensor readings in one model call."""
    artifact = get_artifact_or_503()
    frame = readings_to_frame(readings)
    probabilities = artifact["pipeline"].predict_proba(frame)[:, 1]
    predictions = [
        format_prediction(probability, artifact).model_dump()
        for probability in probabilities
    ]
    return {
        "count": len(predictions),
        "model_name": artifact["model_name"],
        "model_version": artifact["model_version"],
        "predictions": predictions,
    }
