# ForgeGuard Operations Runbook

## 1. Rebuild the model

1. Create and activate the project virtual environment.
2. Install `requirements.txt`.
3. Run `python -m src.data` to fetch and validate the source dataset.
4. Run `python -m src.train` to train, compare, tune and evaluate.
5. Inspect `artifacts/metrics.json`; check the dataset hash, selected model, validation comparison and held-out test metrics.
6. Run `pytest -q` before serving the model.

Never manually edit the generated model file. Retrain from source code and data instead.

## 2. Serve and verify

Start with `uvicorn app.main:app --host 0.0.0.0 --port 8000`.

- `GET /health` checks that the process is alive.
- `GET /ready` checks that a compatible model artifact loads.
- `POST /predict` validates a reading and returns a prediction.

The model is loaded once per API process. Restart the process after replacing the artifact.

## 3. Monitoring plan for a real pilot

The current demo does not collect or persist production telemetry. A real pilot should add:
- Request count, latency, errors and model version.
- Feature distributions by machine and time window.
- Missing/out-of-range sensor values and schema changes.
- Prediction rate and alert rate by machine.
- Confirmed failure outcomes and delayed-label performance.
- Precision/recall and calibration once ground truth is available.

Do not log sensitive operational data without authorization. Avoid logging raw payloads by default.

## 4. Drift and retraining

Compare current feature distributions with the training reference on a regular schedule. Investigate sensor replacement, maintenance changes, firmware changes and machine population changes before retraining. Retraining should require a new evaluation report and an explicit model promotion decision; never automatically promote a model just because a scheduled job completed.

## 5. Deployment checklist

- [ ] Replace synthetic benchmark with permissioned site data.
- [ ] Define prediction horizon and label-generation process.
- [ ] Evaluate chronological and machine-held-out splits.
- [ ] Calibrate probabilities and choose alert thresholds with domain experts.
- [ ] Add authentication, rate limits, TLS and secret management.
- [ ] Add structured metrics and monitoring.
- [ ] Run shadow mode and review false positives/false negatives.
- [ ] Document rollback to the previous model artifact.
