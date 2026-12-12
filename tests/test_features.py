from src.data import FEATURE_COLUMNS, TARGET_COLUMN


def test_features_do_not_include_target_or_failure_modes():
    assert TARGET_COLUMN not in FEATURE_COLUMNS
    for name in ["TWF", "HDF", "PWF", "OSF", "RNF"]:
        assert name not in FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 6
