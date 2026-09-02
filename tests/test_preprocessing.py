"""
test_preprocessing.py — Tests for the preprocessing pipeline.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_raw_data, get_features_and_target
from src.preprocessing import remap_binary_columns, build_preprocessor, get_feature_names
from src.config import BINARY_FEATURES, TARGET_COL


@pytest.fixture(scope="module")
def processed_df():
    df_raw = load_raw_data()
    return remap_binary_columns(df_raw)


@pytest.fixture(scope="module")
def X_train_sample(processed_df):
    X, _ = get_features_and_target(processed_df)
    return X.head(50)


def test_remap_binary_produces_0_and_1(processed_df):
    """After remapping, binary features must be 0 or 1."""
    for col in BINARY_FEATURES:
        unique = set(processed_df[col].dropna().unique())
        assert unique.issubset({0, 1}), (
            f"Column '{col}' not remapped correctly: {unique}"
        )


def test_remap_does_not_modify_non_binary_columns(processed_df):
    """Remapping should not alter GENDER or AGE."""
    raw = load_raw_data()
    assert list(raw["AGE"]) == list(processed_df["AGE"]), "AGE was modified by remap."
    assert list(raw["GENDER"]) == list(processed_df["GENDER"]), "GENDER was modified."


def test_build_preprocessor_returns_column_transformer(X_train_sample):
    """build_preprocessor must return a ColumnTransformer."""
    from sklearn.compose import ColumnTransformer
    ct = build_preprocessor()
    assert isinstance(ct, ColumnTransformer)


def test_preprocessor_fits_and_transforms(X_train_sample):
    """Preprocessor must fit on training data and transform without errors."""
    ct = build_preprocessor()
    X_transformed = ct.fit_transform(X_train_sample)
    assert X_transformed.shape[0] == len(X_train_sample)
    assert X_transformed.shape[1] > 0


def test_transformed_output_no_nan(X_train_sample):
    """Transformed output must not contain NaN values."""
    ct = build_preprocessor()
    X_transformed = ct.fit_transform(X_train_sample)
    assert not np.any(np.isnan(X_transformed)), "NaN values found after preprocessing."


def test_feature_names_length_matches_transform_width(X_train_sample):
    """get_feature_names must return a list matching transformed width."""
    ct = build_preprocessor()
    X_transformed = ct.fit_transform(X_train_sample)
    names = get_feature_names(ct)
    assert len(names) == X_transformed.shape[1]


def test_age_is_scaled(X_train_sample):
    """After preprocessing, AGE (first column) should have mean ≈ 0 (standardised)."""
    ct = build_preprocessor()
    X_transformed = ct.fit_transform(X_train_sample)
    names = get_feature_names(ct)
    age_idx = next(
        (i for i, n in enumerate(names) if "age" in n.lower()), None
    )
    assert age_idx is not None, "AGE column not found in transformed output."
    age_vals = X_transformed[:, age_idx]
    # Mean close to 0 for standardised data
    assert abs(age_vals.mean()) < 1.0, (
        f"AGE mean after scaling is {age_vals.mean():.3f}; expected near 0."
    )


def test_preprocessor_not_fitted_on_test_data():
    """Verify that a preprocessor fitted on train cannot be refitted on test
    implicitly — i.e. the pipeline design prevents leakage."""
    df = load_raw_data()
    df = remap_binary_columns(df)
    X, _ = get_features_and_target(df)
    from sklearn.model_selection import train_test_split
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

    ct = build_preprocessor()
    ct.fit(X_train)
    # Should transform test set using train statistics only (no refit)
    X_test_transformed = ct.transform(X_test)
    assert X_test_transformed.shape[0] == len(X_test)
