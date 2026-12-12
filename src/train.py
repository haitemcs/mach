"""Reproducible training, model selection and held-out evaluation."""
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    fbeta_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FEATURE_COLUMNS, TARGET_COLUMN, prepare_data, validate_frame

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
RANDOM_STATE = 42
MODEL_VERSION = "1.1.0"


def build_preprocessor():
    numeric = [column for column in FEATURE_COLUMNS if column != "Type"]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    category_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("category", category_pipeline, ["Type"]),
    ])


def build_models():
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def choose_threshold(y_true, probabilities):
    """Select a recall-oriented threshold using validation data only."""
    thresholds = np.arange(0.05, 0.96, 0.01)
    scores = [
        fbeta_score(y_true, probabilities >= value, beta=2, zero_division=0)
        for value in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def evaluate(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "average_precision_pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "confusion_matrix_labels_0_1": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
    }


def main():
    started = time.perf_counter()
    data_path = ROOT / "data" / "processed" / "ai4i_prepared.csv"
    if not data_path.exists():
        prepare_data()

    frame = pd.read_csv(data_path)
    validate_frame(frame)
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    X, y = frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]

    # Split once: the test set is never used for model selection or threshold tuning.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=RANDOM_STATE
    )

    comparison, fitted = {}, {}
    for name, estimator in build_models().items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_valid)[:, 1]
        comparison[name] = float(average_precision_score(y_valid, probabilities))
        fitted[name] = (pipeline, probabilities)

    selected_name = max(comparison, key=comparison.get)
    model, validation_probabilities = fitted[selected_name]
    threshold = choose_threshold(y_valid, validation_probabilities)
    test_probabilities = model.predict_proba(X_test)[:, 1]

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    estimator = model.named_steps["model"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(estimator, "feature_importances_"):
        importance_values = estimator.feature_importances_
    else:
        importance_values = np.abs(estimator.coef_[0])
    importance = pd.DataFrame({
        "feature": feature_names, "importance": importance_values
    }).sort_values("importance", ascending=False)
    importance.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)

    report = {
        "project": "ForgeGuard",
        "model_name": selected_name,
        "model_version": MODEL_VERSION,
        "decision_threshold": threshold,
        "selection_metric": "validation average precision (PR-AUC)",
        "validation_model_comparison": comparison,
        "test_metrics": evaluate(y_test, test_probabilities, threshold),
        "split_sizes": {
            "train": len(X_train), "validation": len(X_valid), "test": len(X_test)
        },
        "dataset": {
            "name": "UCI AI4I 2020 Predictive Maintenance",
            "rows": len(frame),
            "failure_rate": float(y.mean()),
            "sha256": data_hash,
        },
        "features": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "training_seconds": round(time.perf_counter() - started, 3),
        "top_features": importance.head(10).to_dict(orient="records"),
        "limitations": [
            "The benchmark is synthetic, not real factory telemetry.",
            "Random stratified splits do not prove future-time or cross-machine generalization.",
            "Predicted probabilities are not guaranteed to be calibrated.",
        ],
    }

    artifact = {
        "pipeline": model,
        "threshold": threshold,
        "model_name": selected_name,
        "model_version": MODEL_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "trained_at_utc": report["created_at_utc"],
        "dataset_sha256": data_hash,
    }
    joblib.dump(artifact, ARTIFACT_DIR / "model.joblib")
    (ARTIFACT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    print(f"\nModel saved: {ARTIFACT_DIR / 'model.joblib'}")


if __name__ == "__main__":
    main()
