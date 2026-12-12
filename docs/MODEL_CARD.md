# ForgeGuard Model Card

## Summary
A binary classifier estimates the probability of a machine-failure label from machine type, temperatures, rotational speed, torque, and tool wear.

## Intended use
Learning, reproducible experimentation with imbalanced classification, and demonstration of model serving.

## Out-of-scope use
Safety-critical decisions, automatic shutdown, or real maintenance scheduling without site-specific validation and approval.

## Data
UCI AI4I 2020 Predictive Maintenance Dataset (dataset 601, 10,000 synthetic observations, CC BY 4.0). It resembles industrial predictive-maintenance data but is not a collection of measurements from a real production fleet.

## Leakage controls
ID fields and failure-mode target columns are excluded. Preprocessing is fitted inside each training pipeline. Model and threshold selection use validation data; the test partition is held out.

## Metrics
The training script reports average precision, precision, recall, F2, accuracy, and a confusion matrix. No performance score should be claimed until the pipeline has actually been run.

## Limitations
Synthetic data may not represent real sensor distributions, failure rates, or machine populations. Random stratified splitting does not prove future-time or cross-machine generalization. Probabilities may be poorly calibrated, and the threshold may not reflect real operational costs. Sensor faults and data drift are not modelled.

## Before deployment
Collect permissioned machine histories, define prediction lead time, validate chronologically and by machine, calibrate probabilities, agree on costs and thresholds with domain experts, monitor drift and outcomes, and run in shadow mode first.
