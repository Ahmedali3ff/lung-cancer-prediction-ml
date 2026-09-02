"""
test_data.py — Tests for data loading and validation.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_raw_data, validate_dataframe, get_features_and_target
from src.config import TARGET_COL, BINARY_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES


@pytest.fixture(scope="module")
def raw_df():
    return load_raw_data()


def test_load_raw_data_returns_dataframe(raw_df):
    """Dataset loads as a DataFrame."""
    assert isinstance(raw_df, pd.DataFrame)


def test_dataset_minimum_rows(raw_df):
    """Dataset must have at least 200 rows."""
    assert len(raw_df) >= 200, f"Only {len(raw_df)} rows found."


def test_dataset_expected_columns(raw_df):
    """All required feature columns must be present."""
    expected = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES + [TARGET_COL]
    for col in expected:
        assert col in raw_df.columns, f"Column '{col}' missing from dataset."


def test_target_column_binary(raw_df):
    """Target must be 0 or 1 (encoded from YES/NO)."""
    unique = set(raw_df[TARGET_COL].dropna().unique())
    assert unique.issubset({0, 1}), f"Unexpected target values: {unique}"


def test_no_missing_target(raw_df):
    """Target column must have no missing values."""
    assert raw_df[TARGET_COL].isna().sum() == 0


def test_age_is_positive(raw_df):
    """AGE values should all be positive integers."""
    assert (raw_df["AGE"] > 0).all()


def test_binary_features_are_1_or_2_in_raw(raw_df):
    """Binary features in raw file should be 1 or 2 before remapping."""
    for col in BINARY_FEATURES:
        unique = set(raw_df[col].dropna().unique())
        assert unique.issubset({1, 2}), (
            f"Column '{col}' has unexpected values: {unique}"
        )


def test_gender_values(raw_df):
    """GENDER must only contain M and F."""
    unique = set(raw_df["GENDER"].unique())
    assert unique.issubset({"M", "F"}), f"Unexpected GENDER values: {unique}"


def test_get_features_and_target(raw_df):
    """Split returns correct shapes."""
    X, y = get_features_and_target(raw_df)
    assert X.shape[0] == raw_df.shape[0]
    assert X.shape[1] == raw_df.shape[1] - 1
    assert len(y) == raw_df.shape[0]
    assert TARGET_COL not in X.columns


def test_validate_dataframe_passes(raw_df):
    """validate_dataframe should not raise on the real dataset."""
    # Should not raise
    validate_dataframe(raw_df)


def test_no_completely_empty_columns(raw_df):
    """No column should be entirely null."""
    for col in raw_df.columns:
        assert raw_df[col].notna().any(), f"Column '{col}' is entirely null."
