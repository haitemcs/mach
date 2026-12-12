# ForgeGuard — End-to-End Predictive Maintenance ML System

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-orange)
![Tests](https://img.shields.io/badge/tests-pytest-informational)

ForgeGuard is a portfolio-grade machine-learning engineering project. It takes an imbalanced industrial sensor dataset through validation, feature preprocessing, model comparison, threshold selection, held-out evaluation, model packaging, API inference, and a small operator dashboard.

> **Important:** UCI AI4I 2020 is a synthetic benchmark. ForgeGuard demonstrates engineering practices; it is not validated for real factories or safety-critical decisions.

## What this project demonstrates

- Data ingestion and schema/quality validation
- Leakage-aware feature selection and sklearn preprocessing pipelines
- Imbalanced classification (logistic regression vs random forest)
- Validation-based model selection and F2 threshold tuning
- A strictly held-out test report (PR-AUC, ROC-AUC, precision, recall, F2, confusion matrix)
- Versioned model artifact with dataset hash and environment metadata
- FastAPI inference, request validation, health/readiness endpoints
- Streamlit operator interface, Docker packaging, automated tests and CI

## System flow

```text
UCI AI4I dataset
      |
      v
validate schema + values ---> SHA-256 dataset fingerprint
      |
      v
train / validation / test split (stratified, fixed seed)
      |
      +--> Logistic Regression ----+
      |                            |
      +--> Random Forest ----------+--> choose by validation PR-AUC
                                           |
                                  tune threshold by validation F2
                                           |
                                  evaluate once on held-out test
                                           |
                             model.joblib + metrics.json + feature_importance.csv
                                           |
                              FastAPI /predict ---- Streamlit dashboard
```

## Dataset and leakage controls

The project downloads dataset 601 from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i). It contains 10,000 synthetic observations.

Features available to the model at prediction time:
- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

The target is `Machine failure`. IDs and failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded because they reveal information unavailable at prediction time.

Citation: Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. DOI: 10.24432/C5HS5C. Dataset license: CC BY 4.0.

## Run locally (Windows PowerShell)

```powershell
git clone https://github.com/haitemcs/mach.git
cd mach
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.data
python -m src.train
pytest -q
uvicorn app.main:app --reload
```

Open API docs at http://127.0.0.1:8000/docs. In another terminal run `streamlit run dashboard.py`.

## Run locally (Linux/macOS)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.data
python -m src.train
pytest -q
uvicorn app.main:app --reload
```

## API

- `GET /` — service information
- `GET /health` — liveness check
- `GET /ready` — verifies the model artifact can be loaded
- `POST /predict` — returns probability, selected threshold, decision, risk band and model version

Example body:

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

The API validates ranges and basic physical consistency. Example values demonstrate the request shape only; they are not a real maintenance recommendation.

## Evaluation

Run `python -m src.train`. The report is saved to `artifacts/metrics.json`. PR-AUC is used for model selection because failures are rare. The decision threshold is selected on validation F2 to weight recall more heavily. The test set is held out until final evaluation.

Do not quote performance numbers until you have run the pipeline and inspected the generated report. Do not treat synthetic benchmark performance as evidence of real-world reliability.

## Docker

Train first so that `artifacts/model.joblib` exists, then:

```bash
docker build -t forgeguard .
docker run --rm -p 8000:8000 forgeguard
```

## Repository map

```text
app/                 FastAPI service and Pydantic schemas
src/data.py          Dataset download and validation
src/train.py         Training, comparison, threshold tuning, evaluation
tests/               API contract and data-safety tests
docs/MODEL_CARD.md   Intended use, limitations and risk
docs/OPERATIONS.md   Runbook, monitoring and deployment checklist
artifacts/           Generated model and reports (not committed)
data/                Downloaded/prepared data (not committed)
dashboard.py         Streamlit client
Dockerfile           Container image for the API
```

## Production-readiness gaps (deliberately documented)

Before any real deployment: obtain permissioned site data, define prediction lead time, split by time and machine, calibrate probabilities, agree alert costs with maintenance specialists, monitor data/prediction drift and confirmed outcomes, secure the service, and run in shadow mode. This repository is a learning system, not an autonomous maintenance controller.

## License

Project code: MIT. The dataset has its own CC BY 4.0 license and is fetched at runtime rather than redistributed.
