from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.main import app, load_model

client = TestClient(app)

VALID_READING = {
    "machine_type": "M",
    "air_temperature_k": 300.1,
    "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.0,
    "tool_wear_min": 120,
}


def test_root_and_liveness():
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "ok"


def test_invalid_machine_type_is_rejected():
    payload = {**VALID_READING, "machine_type": "X"}
    assert client.post("/predict", json=payload).status_code == 422


def test_invalid_physical_reading_is_rejected():
    payload = {**VALID_READING, "process_temperature_k": 290}
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_model_returns_service_unavailable(monkeypatch):
    load_model.cache_clear()
    monkeypatch.setattr("app.main.load_model", lambda: (_ for _ in ()).throw(FileNotFoundError("not trained")))
    response = client.post("/predict", json=VALID_READING)
    assert response.status_code == 503


def test_prediction_response_contract(monkeypatch):
    class FakePipeline:
        def predict_proba(self, frame):
            assert list(frame.columns) == [
                "Type", "Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
            ]
            return np.array([[0.1, 0.8]])

    monkeypatch.setattr("app.main.load_model", lambda: {
        "pipeline": FakePipeline(), "threshold": 0.4,
        "model_name": "test_model", "model_version": "test",
        "feature_columns": [
            "Type", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
        ],
    })
    response = client.post("/predict", json=VALID_READING)
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] == 1
    assert result["risk_level"] == "high"
    assert result["failure_probability"] == 0.8


@pytest.fixture(autouse=True)
def clear_model_cache():
    load_model.cache_clear()
    yield
    load_model.cache_clear()
