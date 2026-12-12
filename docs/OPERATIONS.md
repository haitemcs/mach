# ForgeGuard Operations Runbook

## 1. Rebuild the model

1. Create and activate the project virtual environment.
2. Install `requirements.txt`.
3. Run `python -m src.data` to fetch and validate the benchmark.
4. Run `python -m src.train` to compare models, calibrate the selected model, tune the threshold and evaluate the held-out test partition.
5. Inspect `artifacts/metrics.json` and `artifacts/feature_importance.csv`.
6. Run `pytest -q` before serving.

The test partition must not be used for model selection, calibration, threshold tuning or feature engineering. Do not manually edit the generated model artifact.

## 2. Experiment tracking

Install optional tracking dependencies with `pip install -r requirements-ml.txt`. Then run `python -m src.train --mlflow` and start the local UI with `mlflow ui`.

Each run records model identity, dataset hash, random seed, decision threshold, validation model-comparison scores, held-out test metrics and report artifacts. The default tracking store is local. Do not put credentials or sensitive production data in run parameters or tags.

## 3. Serve and verify

Start with `uvicorn app.main:app --host 0.0.0.0 --port 8000`.

- `GET /health` checks that the process is alive.
- `GET /ready` checks that a compatible model artifact loads.
- `POST /predict` scores one reading.
- `POST /predict/batch` scores 1–500 readings in one request.

The model is cached once per API process. Restart the process after replacing the artifact. Pin compatible Python and scikit-learn versions when promoting artifacts.

## 4. Feature drift monitoring

Run `python -m src.monitor --reference data/processed/ai4i_prepared.csv --current incoming.csv`.

The report uses Population Stability Index (PSI) per feature. Values below 0.10 are labelled stable, 0.10–0.25 moderate shift, and 0.25 or higher large shift. Treat these as screening thresholds only. PSI does not measure prediction quality or prove model degradation.

A real deployment should additionally monitor:
- Request volume, latency, error rate and model version.
- Missing, invalid and out-of-range sensor values.
- Feature distributions by machine and time window.
- Prediction and alert rates by machine.
- Confirmed failure outcomes and delayed-label performance.
- Precision, recall, calibration and operational cost when labels arrive.

Do not log sensitive operational payloads without authorization.

## 5. Deployment and promotion checklist

- [ ] Replace synthetic benchmark data with permissioned site data.
- [ ] Define prediction horizon and label-generation process.
- [ ] Evaluate chronological and machine-held-out splits.
- [ ] Validate calibration and choose thresholds with domain experts.
- [ ] Add authentication, TLS, rate limits and secret management.
- [ ] Add persistent metrics and monitoring.
- [ ] Run shadow mode and review false positives/false negatives.
- [ ] Require human approval before operational action.
- [ ] Keep a rollback path to the previous model artifact.
