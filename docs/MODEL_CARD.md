# ForgeGuard Model Card

## Summary
Binary classifier estimating the UCI AI4I 2020 machine-failure label from machine type, temperatures, rotational speed, torque and tool wear.

## Intended use
Education, reproducible experimentation with imbalanced classification, and demonstration of an ML inference and monitoring workflow.

## Out-of-scope use
Safety-critical decisions, autonomous shutdown, real maintenance scheduling, or claims of factory reliability.

## Data
UCI AI4I 2020 Predictive Maintenance Dataset (dataset 601; 10,000 synthetic observations; CC BY 4.0). This is a synthetic benchmark, not a collection of actual production-factory sensor histories.

## Leakage controls
Identifiers and failure-mode columns are excluded. Preprocessing is fitted inside the sklearn pipeline. Model selection uses validation PR-AUC. Sigmoid calibration is fitted on the training partition only. The decision threshold is selected on validation F2. The test partition is reserved for final evaluation.

## Calibration and evaluation
The training script reports PR-AUC, ROC-AUC, Brier score, precision, recall, F2, accuracy and a confusion matrix for validation and held-out test partitions. Results are generated locally in `artifacts/metrics.json`; no score is claimed in this document.

## Monitoring
The repository includes a PSI feature-distribution comparison utility. PSI is a data-drift screening measure, not a model-performance metric. Real performance monitoring requires confirmed outcomes and delayed-label evaluation.

## Known limitations
- Synthetic observations may not represent real sensor distributions or failure mechanisms.
- Random stratified splitting does not establish future-time or cross-machine generalization.
- Calibration on this benchmark does not establish calibration in a real factory.
- The chosen threshold optimizes validation F2, not a factory's economic or safety costs.
- The demo does not persist requests or receive delayed ground-truth outcomes.
- The model has not been validated for operational maintenance decisions.

## Before real deployment
Collect permissioned machine histories, define prediction lead time, validate chronologically and by machine, calibrate probabilities, agree on costs and thresholds with domain experts, monitor drift and outcomes, secure the service, and run in shadow mode first.
