from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET_COLUMN = "Machine failure"


def load_source_data() -> pd.DataFrame:
    """Fetch UCI dataset 601 and keep only prediction-time inputs."""
    dataset = fetch_ucirepo(id=601)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()

    missing = [name for name in FEATURE_COLUMNS if name not in features.columns]
    if missing:
        raise ValueError(f"Missing expected features: {missing}")
    if TARGET_COLUMN not in targets.columns:
        raise ValueError(f"Missing target: {TARGET_COLUMN}")

    frame = features[FEATURE_COLUMNS].copy()
    frame[TARGET_COLUMN] = targets[TARGET_COLUMN].astype(int).values
    return frame


def prepare_data() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_source_data()
    output = PROCESSED_DIR / "ai4i_prepared.csv"
    frame.to_csv(output, index=False)
    print(f"Saved {len(frame):,} rows to {output}")
    print(frame[TARGET_COLUMN].value_counts(normalize=True).rename("share"))
    return output


if __name__ == "__main__":
    prepare_data()
