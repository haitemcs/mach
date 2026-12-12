"""Download and validate the UCI AI4I 2020 predictive-maintenance benchmark."""
from pathlib import Path
import hashlib
import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FEATURE_COLUMNS = [
    "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"
NUMERIC_COLUMNS = FEATURE_COLUMNS[1:]


def validate_frame(frame: pd.DataFrame) -> None:
    """Fail early when source data changes or contains invalid values."""
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if frame[required].isnull().any().any():
        raise ValueError("Dataset contains missing values in model columns.")
    if not set(frame[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only binary labels 0 and 1.")
    if not set(frame["Type"].unique()).issubset({"L", "M", "H"}):
        raise ValueError("Unexpected machine type found.")
    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"Expected numeric values in {column}.")
    if (frame["Rotational speed [rpm]"] <= 0).any():
        raise ValueError("Rotational speed must be positive.")
    if (frame["Tool wear [min]"] < 0).any():
        raise ValueError("Tool wear cannot be negative.")


def load_source_data() -> pd.DataFrame:
    """Fetch dataset 601 and keep only features available at prediction time."""
    dataset = fetch_ucirepo(id=601)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    if TARGET_COLUMN not in targets.columns:
        raise ValueError(f"Missing target: {TARGET_COLUMN}")
    frame = features[FEATURE_COLUMNS].copy()
    frame[TARGET_COLUMN] = targets[TARGET_COLUMN].astype(int).values
    validate_frame(frame)
    return frame


def prepare_data() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_source_data()
    output = PROCESSED_DIR / "ai4i_prepared.csv"
    frame.to_csv(output, index=False)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"Rows: {len(frame):,} | failure rate: {frame[TARGET_COLUMN].mean():.3%}")
    print(f"SHA256: {digest}")
    print(f"Saved validated data to {output}")
    return output


if __name__ == "__main__":
    prepare_data()
