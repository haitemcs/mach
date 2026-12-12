# ForgeGuard — ML Engineering Project

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-orange)
![CI](https://github.com/haitemcs/mach/actions/workflows/ci.yml/badge.svg)

ForgeGuard is an end-to-end predictive-maintenance ML system. It demonstrates data validation, leakage-aware training, model comparison, probability calibration, threshold selection, model packaging, online and batch inference, experiment tracking, and feature-drift analysis.

> **Dataset limitation:** UCI AI4I 2020 is a synthetic benchmark. This project demonstrates engineering methods; it is not validated for real factories or safety-critical decisions.

## Architecture

```text
UCI AI4I benchmark
       |
       v
schema + range validation ---- dataset SHA-256
       |
       v
stratified train / validation / test split
       |
       +---- Logistic Regression
       |
       +---- Random Forest
                    |
             validation PR-AUC
                    |
             select candidate
                    |
       sigmoid calibration (training split only)
                    |
       validation F2 threshold tuning
                    |
        one-time held-out test evaluation
                    |
      model.joblib + metrics.json + feature importance
                    |
           +--------+---------+
           |                  |
       FastAPI             MLflow
    single/batch API    experiment history
           |
      Streamlit UI

Training reference CSV ---- new sensor CSV
                |                |
                +--- PSI drift --+
                         |
                    drift report
```

## Engineering capabilities

### Data and model development
- Explicit feature allowlist; failure-mode labels and identifiers are excluded.
- Schema, null, type, and basic physical-range validation.
- Train/validation/test split with a fixed random seed.
- Logistic Regression and Random Forest model comparison using validation PR-AUC.
- Sigmoid probability calibration fitted on training data only.
- F2-based operating threshold selected on validation data.
- Held-out test metrics: PR-AUC, ROC-AUC, Brier score, precision, recall, F2, accuracy, confusion matrix.
- Dataset fingerprint, package versions, model version, split sizes and training duration recorded in the report.

### Serving
- FastAPI endpoints: liveness, readiness, single prediction and batch prediction.
- Pydantic request validation and a maximum batch size of 500.
- Model artifact schema checks and version metadata.
- Streamlit operator dashboard.
- Docker packaging.

### MLOps and monitoring
- GitHub Actions CI runs the test suite on pushes and pull requests.
- Optional MLflow experiment tracking (local tracking store).
- PSI-based feature drift report comparing a reference dataset with incoming data.
- Model card and operations runbook document intended use, limitations and promotion requirements.

## Dataset

Download source: [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i). It contains 10,000 synthetic observations.

Model inputs:
- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Target: Machine failure. Failure-mode columns (TWF, HDF, PWF, OSF, RNF) and identifiers are not model inputs because they are unavailable or leak target information at prediction time.

Citation: Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. DOI: 10.24432/C5HS5C. Dataset license: CC BY 4.0.

## Local setup

### Linux / macOS
```bash
git clone https://github.com/haitemcs/mach.git
cd mach
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.data
python -m src.train
pytest -q
uvicorn app.main:app --reload
```

### Windows PowerShell
```powershell
git clone https://github.com/haitemcs/mach.git
cd mach
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.data
python -m src.train
pytest -q
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive API documentation. In a second terminal, run `streamlit run dashboard.py`.

## Experiment tracking with MLflow

MLflow is optional so the base API and tests remain lightweight.

```bash
pip install -r requirements-ml.txt
python -m src.train --mlflow
mlflow ui
```

Open http://127.0.0.1:5000 to inspect runs, parameters, metrics and model artifacts. Tracking uses a local MLflow store by default. Configure a remote tracking server only when you have one.

## Feature drift monitoring

Prepare a CSV of incoming sensor readings with the six model input columns. It does not need the target label.

```bash
python -m src.monitor \
  --reference data/processed/ai4i_prepared.csv \
  --current incoming_readings.csv \
  --output artifacts/drift_report.json
```

PSI interpretation used by the report:
- below 0.10: stable
- 0.10 to below 0.25: moderate shift
- 0.25 or higher: large shift

These are screening thresholds, not universal laws. PSI measures feature-distribution change; it does not prove that model accuracy has fallen. Validate alerts against confirmed outcomes.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Service metadata |
| GET | /health | Process liveness |
| GET | /ready | Model readiness |
| POST | /predict | Score one sensor reading |
| POST | /predict/batch | Score 1–500 readings |

Example request:

```json
{
  "machine_type": "M",
  "air_temperature_k": 300.1,
  "process_temperature_k": 310.0,
  "rotational_speed_rpm": 1500,
  "torque_nm": 40.0,
  "tool_wear_min": 120
}
```

The response includes probability, threshold, binary prediction, risk label and model version. Example values demonstrate the API contract, not a maintenance recommendation.

## Docker

Train the model first so that `artifacts/model.joblib` exists locally. Then:

```bash
docker build -t forgeguard .
docker run --rm -p 8000:8000 forgeguard
```

## Repository layout

```text
app/                 FastAPI inference service and schemas
src/data.py          Dataset download and validation
src/train.py         Model comparison, calibration and evaluation
src/monitor.py       PSI feature-drift report
tests/               API, batch and drift tests
docs/MODEL_CARD.md   Intended use and limitations
docs/OPERATIONS.md   Training, serving, monitoring and deployment runbook
artifacts/           Generated model and reports (local output)
data/                Downloaded and prepared data (local output)
dashboard.py         Streamlit dashboard
requirements-ml.txt  Optional MLflow dependency
```

## What is still required before a real industrial pilot?

1. Replace the synthetic benchmark with permissioned sensor histories from the target environment.
2. Define the prediction horizon and how failure labels are generated.
3. Validate chronologically and across held-out machines, not only with random splits.
4. Agree on false-positive and false-negative costs with maintenance specialists.
5. Validate calibration and thresholds against real operational outcomes.
6. Add authentication, TLS, rate limits, secrets management and access controls.
7. Monitor delayed labels, model performance, data quality and drift.
8. Run in shadow mode and require human review before any operational action.

## License

Project code: MIT. The dataset has its own CC BY 4.0 license and is downloaded at runtime.
