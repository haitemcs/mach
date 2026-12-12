import pandas as pd
import pytest

from src.data import FEATURE_COLUMNS, TARGET_COLUMN, validate_frame


def test_features_exclude_target_and_failure_modes():
    assert TARGET_COLUMN not in FEATURE_COLUMNS
    for name in ["TWF", "HDF", "PWF", "OSF", "RNF", "UDI", "Product ID"]:
        assert name not in FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 6


def test_dataset_validation_accepts_valid_rows():
    frame = pd.DataFrame([{
        "Type": "M", "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0, "Tool wear [min]": 100, "Machine failure": 0,
    }])
    validate_frame(frame)


def test_dataset_validation_rejects_missing_values():
    frame = pd.DataFrame([{
        "Type": "M", "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0, "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0, "Tool wear [min]": 100, "Machine failure": None,
    }])
    with pytest.raises(ValueError):
        validate_frame(frame)
