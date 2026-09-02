"""
test_model.py — Tests for model training, prediction output, and persistence.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_raw_data, get_features_and_target
from src.preprocessing import remap_binary_columns
from src.train import (
    build_full_pipeline,
    get_baseline_models,
    cross_validate_model,
)
from src.config import RANDOM_STATE, TARGET_COL


@pytest.fixture(scope="module")
def split_data():
    """Return a train/test split of the processed dataset."""
    df = remap_binary_columns(load_raw_data())
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def test_baseline_models_dict_not_empty():
    """get_baseline_models should return at least 3 models."""
    models = get_baseline_models()
    assert len(models) >= 3


@pytest.mark.parametrize("model_name", ["Logistic Regression", "Random Forest"])
def test_pipeline_fits_and_predicts(split_data, model_name):
    """Each model pipeline must fit and predict correct output shape."""
    X_train, X_test, y_train, y_test = split_data
    models   = get_baseline_models()
    pipeline = build_full_pipeline(models[model_name])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    assert len(preds) == len(y_test), "Prediction length mismatch."
    assert set(preds).issubset({0, 1}), f"Unexpected prediction values: {set(preds)}"


def test_predict_proba_returns_valid_probabilities(split_data):
    """predict_proba must return values in [0, 1] summing to 1."""
    X_train, X_test, y_train, y_test = split_data
    pipeline = build_full_pipeline(get_baseline_models()["Random Forest"])
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2), "Wrong proba shape."
    assert np.all(proba >= 0) and np.all(proba <= 1), "Probabilities out of range."
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_no_nan_in_predictions(split_data):
    """Model predictions must not contain NaN."""
    X_train, X_test, y_train, y_test = split_data
    pipeline = build_full_pipeline(get_baseline_models()["Logistic Regression"])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    assert not np.any(np.isnan(preds)), "NaN found in predictions."


def test_cross_validation_returns_expected_keys(split_data):
    """CV result dict must contain all metric keys."""
    X_train, _, y_train, _ = split_data
    pipeline = build_full_pipeline(get_baseline_models()["Decision Tree"])
    cv_result = cross_validate_model(pipeline, X_train, y_train, cv=3)

    expected_keys = [
        "cv_accuracy_mean", "cv_accuracy_std",
        "cv_precision_mean", "cv_recall_mean",
        "cv_f1_mean", "cv_roc_auc_mean",
    ]
    for key in expected_keys:
        assert key in cv_result, f"Missing CV key: {key}"


def test_cv_metrics_in_valid_range(split_data):
    """All CV metric means must be between 0 and 1."""
    X_train, _, y_train, _ = split_data
    pipeline = build_full_pipeline(get_baseline_models()["Logistic Regression"])
    cv_result = cross_validate_model(pipeline, X_train, y_train, cv=3)

    for key in ["cv_accuracy_mean", "cv_precision_mean",
                "cv_recall_mean", "cv_f1_mean", "cv_roc_auc_mean"]:
        val = cv_result[key]
        assert 0.0 <= val <= 1.0, f"{key} = {val} is out of [0, 1]."


def test_model_serialisation(split_data, tmp_path):
    """A fitted pipeline must serialise and reload correctly with joblib."""
    import joblib
    X_train, X_test, y_train, y_test = split_data
    pipeline = build_full_pipeline(get_baseline_models()["Random Forest"])
    pipeline.fit(X_train, y_train)

    save_path = tmp_path / "test_model.joblib"
    joblib.dump(pipeline, save_path)

    loaded = joblib.load(save_path)
    preds_original = pipeline.predict(X_test)
    preds_loaded   = loaded.predict(X_test)
    np.testing.assert_array_equal(preds_original, preds_loaded)


def test_random_state_reproducibility(split_data):
    """Two pipelines with the same random state must produce identical predictions."""
    X_train, X_test, y_train, _ = split_data
    from sklearn.ensemble import RandomForestClassifier
    from src.config import RANDOM_STATE

    p1 = build_full_pipeline(
        RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)
    )
    p2 = build_full_pipeline(
        RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)
    )
    p1.fit(X_train, y_train)
    p2.fit(X_train, y_train)

    np.testing.assert_array_equal(
        p1.predict(X_test), p2.predict(X_test),
        err_msg="Same random_state should produce identical predictions."
    )
