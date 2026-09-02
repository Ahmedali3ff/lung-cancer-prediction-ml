"""
train.py — Model definition, cross-validation, hyperparameter tuning,
and final model training.

All estimators are wrapped in a full sklearn Pipeline so that the
preprocessor is re-fitted on the training fold in every CV iteration,
preventing any data leakage.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import CV_FOLDS, RANDOM_STATE
from src.preprocessing import build_preprocessor

logger = logging.getLogger(__name__)


# ── Model catalogue ──────────────────────────────────────────────────────────

def get_baseline_models() -> dict[str, Any]:
    """Return a dict of {name: unfitted sklearn estimator}.

    All random states are fixed for reproducibility.
    class_weight='balanced' is used on applicable models because the
    dataset has a class imbalance (~73 % YES).  This avoids artificially
    inflated accuracy from predicting the majority class.
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
        ),
        "SVM": CalibratedClassifierCV(
            SVC(class_weight="balanced", random_state=RANDOM_STATE),
            ensemble=False,
        ),
    }


# ── Pipeline factory ─────────────────────────────────────────────────────────

def build_full_pipeline(estimator: Any) -> Pipeline:
    """Wrap preprocessor + estimator in a single Pipeline.

    The pipeline guarantees that the ColumnTransformer is fitted only on
    the training data within each cross-validation fold.
    """
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier",   estimator),
    ])


# ── Cross-validation ─────────────────────────────────────────────────────────

def cross_validate_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = CV_FOLDS,
) -> dict[str, float]:
    """Run stratified k-fold CV and return mean ± std for key metrics.

    Why stratified CV for a medical problem?
    -----------------------------------------
    Stratified folds preserve the class ratio in each fold, which is
    critical when the positive class (cancer) is relatively rare.
    Using plain accuracy as the sole criterion would be misleading;
    Recall and F1 are more meaningful because missing a cancer case
    (false negative) has greater clinical consequences than a false alarm.

    Parameters
    ----------
    pipeline : Pipeline
        A full preprocessing + classifier pipeline.
    X : pd.DataFrame
        Feature matrix (unsplit or training portion).
    y : pd.Series
        Binary target.
    cv : int
        Number of folds.

    Returns
    -------
    dict[str, float]
        Keys: accuracy, precision, recall, f1, roc_auc (means and stds).
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)

    scoring = {
        "accuracy":  "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall":    make_scorer(recall_score,    zero_division=0),
        "f1":        make_scorer(f1_score,        zero_division=0),
        "roc_auc":   "roc_auc",
    }

    results = cross_validate(
        pipeline, X, y,
        cv=skf,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1,
    )

    summary: dict[str, float] = {}
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        scores = results[f"test_{metric}"]
        summary[f"cv_{metric}_mean"] = float(np.mean(scores))
        summary[f"cv_{metric}_std"]  = float(np.std(scores))

    return summary


# ── Baseline comparison ───────────────────────────────────────────────────────

def run_baseline_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Train and cross-validate all baseline models; return results table.

    Parameters
    ----------
    X_train, y_train : training data only (test set never touched here).

    Returns
    -------
    pd.DataFrame
        One row per model with CV metric columns.
    """
    models   = get_baseline_models()
    rows: list[dict[str, Any]] = []

    for name, estimator in models.items():
        logger.info("Cross-validating: %s", name)
        pipeline = build_full_pipeline(estimator)
        cv_scores = cross_validate_model(pipeline, X_train, y_train)
        rows.append({"Model": name, **cv_scores})
        logger.info(
            "  Accuracy=%.3f  Recall=%.3f  F1=%.3f  ROC-AUC=%.3f",
            cv_scores["cv_accuracy_mean"],
            cv_scores["cv_recall_mean"],
            cv_scores["cv_f1_mean"],
            cv_scores["cv_roc_auc_mean"],
        )

    return pd.DataFrame(rows)


# ── Hyperparameter tuning ────────────────────────────────────────────────────

def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[Pipeline, dict[str, Any]]:
    """Grid-search Random Forest hyperparameters on the training set only.

    Search space is intentionally compact to run in < 5 min on a laptop.

    Returns
    -------
    best_pipeline : Pipeline
        Refitted on full X_train with best params.
    best_params : dict
    """
    logger.info("Tuning Random Forest …")
    base_pipeline = build_full_pipeline(
        RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    )

    param_grid = {
        "classifier__n_estimators":      [100, 200, 300],
        "classifier__max_depth":         [None, 10, 20],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf":  [1, 2],
    }

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                          random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        base_pipeline,
        param_grid,
        cv=skf,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)
    logger.info("Best RF params: %s", grid_search.best_params_)
    logger.info("Best RF CV ROC-AUC: %.4f", grid_search.best_score_)

    return grid_search.best_estimator_, grid_search.best_params_


def tune_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[Pipeline, dict[str, Any]]:
    """Grid-search Gradient Boosting hyperparameters on training set only."""
    logger.info("Tuning Gradient Boosting …")
    base_pipeline = build_full_pipeline(
        GradientBoostingClassifier(random_state=RANDOM_STATE)
    )

    param_grid = {
        "classifier__n_estimators":  [100, 200],
        "classifier__learning_rate": [0.05, 0.1, 0.2],
        "classifier__max_depth":     [2, 3, 4],
        "classifier__subsample":     [0.8, 1.0],
    }

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                          random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        base_pipeline,
        param_grid,
        cv=skf,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)
    logger.info("Best GB params: %s", grid_search.best_params_)
    logger.info("Best GB CV ROC-AUC: %.4f", grid_search.best_score_)

    return grid_search.best_estimator_, grid_search.best_params_


def tune_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[Pipeline, dict[str, Any]]:
    """Grid-search Logistic Regression regularisation strength."""
    logger.info("Tuning Logistic Regression …")
    base_pipeline = build_full_pipeline(
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    )

    param_grid = {
        "classifier__C":       [0.01, 0.1, 1.0, 10.0],
        "classifier__solver":  ["lbfgs", "liblinear"],
    }

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                          random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        base_pipeline,
        param_grid,
        cv=skf,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    grid_search.fit(X_train, y_train)
    logger.info("Best LR params: %s", grid_search.best_params_)
    logger.info("Best LR CV ROC-AUC: %.4f", grid_search.best_score_)

    return grid_search.best_estimator_, grid_search.best_params_
