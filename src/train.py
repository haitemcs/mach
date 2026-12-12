import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    fbeta_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FEATURE_COLUMNS, TARGET_COLUMN, prepare_data

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
RANDOM_STATE = 42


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
    """Choose a recall-oriented threshold using validation data only."""
    thresholds = np.arange(0.05, 0.96, 0.01)
    scores = [
        fbeta_score(y_true, probabilities >= value, beta=2, zero_division=0)
        for value in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def main():
    data_path = ROOT / "data" / "processed" / "ai4i_prepared.csv"
    if not data_path.exists():
        prepare_data()

    frame = pd.read_csv(data_path)
    X = frame[FEATURE_COLUMNS]
    y = frame[TARGET_COLUMN]

    # Reserve the test partition before model selection or threshold tuning.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=RANDOM_STATE
    )

    scores = {}
    fitted = {}
    for name, estimator in build_models().items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_valid)[:, 1]
        scores[name] = average_precision_score(y_valid, probabilities)
        fitted[name] = (pipeline, probabilities)

    best_name = max(scores, key=scores.get)
    model, valid_probabilities = fitted[best_name]
    threshold = choose_threshold(y_valid, valid_probabilities)

    # The held-out test partition is used only for the final report.
    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    metrics = {
        "model_name": best_name,
        "model_version": "1.0.0",
        "threshold": threshold,
        "validation_model_comparison_average_precision": {
            key: float(value) for key, value in scores.items()
        },
        "test_average_precision": float(average_precision_score(y_test, test_probabilities)),
        "test_precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "test_f2": float(fbeta_score(y_test, test_predictions, beta=2, zero_division=0)),
        "test_accuracy": float(accuracy_score(y_test, test_predictions)),
        "test_confusion_matrix": confusion_matrix(y_test, test_predictions).tolist(),
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_valid)),
            "test": int(len(X_test)),
        },
        "feature_columns": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Save model-level feature importance to make the result easier to inspect.
    estimator = model.named_steps["model"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(estimator, "feature_importances_"):
        importance_values = estimator.feature_importances_
    else:
        importance_values = np.abs(estimator.coef_[0])
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importance_values,
    }).sort_values("importance", ascending=False)
    importance.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)
    metrics["top_features"] = importance.head(10).to_dict(orient="records")

    joblib.dump({
        "pipeline": model,
        "threshold": threshold,
        "model_name": best_name,
        "model_version": "1.0.0",
        "feature_columns": FEATURE_COLUMNS,
    }, ARTIFACT_DIR / "model.joblib")
    (ARTIFACT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {ARTIFACT_DIR / 'model.joblib'}")


if __name__ == "__main__":
    main()
