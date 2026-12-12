# ForgeGuard Model Card

## Summary
Binary classifier estimating the probability of the UCI AI4I 2020 machine-failure label from machine type, temperatures, rotational speed, torque and tool wear.

## Intended use
Education, reproducible experimentation with imbalanced classification, and demonstration of an ML inference service.

## Out-of-scope use
Safety-critical decisions, autonomous shutdown, real maintenance scheduling, or claims of factory reliability.

## Data
UCI AI4I 2020 Predictive Maintenance Dataset (dataset 601; 10,000 synthetic observations; CC BY 4.0). The dataset is a benchmark and is not a collection of actual production-factory sensor histories.

## Leakage controls
IDs and failure-mode columns are excluded. Preprocessing is fitted inside the training pipeline. Model selection and threshold tuning use validation data; the test partition is reserved for final evaluation.

## Evaluation
The training script reports PR-AUC, ROC-AUC, precision, recall, F2, accuracy and a confusion matrix. Results are generated locally in `artifacts/metrics.json`; no score is claimed in this document.

## Known limitations
- Synthetic observations may not represent real sensor distributions or failure mechanisms.
- Random stratified splitting does not establish future-time or cross-machine generalization.
- Probabilities may be poorly calibrated.
- The chosen threshold optimizes validation F2, not a real factory's economic or safety costs.
- The demo does not yet persist requests, monitor drift, or receive delayed ground-truth outcomes.

## Before real deployment
Collect permissioned machine histories, define prediction lead time, validate chronologically and by machine, calibrate probabilities, agree on costs and thresholds with domain experts, monitor drift and outcomes, secure the service, and run in shadow mode first.
