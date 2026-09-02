"""
evaluate.py — Final test-set evaluation, plotting helpers, and
feature-importance analysis.

The test set is touched *exactly once* — here — after the final
model has been selected and tuned on the training data alone.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, FINAL_METRICS_FILE, METRICS_DIR, RANDOM_STATE
from src.utils import save_figure, save_json

logger = logging.getLogger(__name__)


# ── Core evaluation ───────────────────────────────────────────────────────────

def evaluate_on_test_set(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute all evaluation metrics on the held-out test set.

    Parameters
    ----------
    pipeline : Pipeline
        Fully fitted preprocessing + classifier pipeline.
    X_test, y_test : test split (never seen during training or tuning).

    Returns
    -------
    dict
        accuracy, precision, recall, f1, roc_auc, confusion_matrix (list)
    """
    y_pred      = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics: dict[str, Any] = {
        "accuracy":         float(accuracy_score(y_test, y_pred)),
        "precision":        float(precision_score(y_test, y_pred, zero_division=0)),
        "recall":           float(recall_score(y_test, y_pred, zero_division=0)),
        "f1":               float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc":          float(roc_auc_score(y_test, y_pred_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }

    logger.info("─── Test-Set Metrics ───────────────────────────────")
    logger.info("  Accuracy : %.4f", metrics["accuracy"])
    logger.info("  Precision: %.4f", metrics["precision"])
    logger.info("  Recall   : %.4f", metrics["recall"])
    logger.info("  F1-Score : %.4f", metrics["f1"])
    logger.info("  ROC-AUC  : %.4f", metrics["roc_auc"])

    report = classification_report(y_test, y_pred,
                                   target_names=["No Cancer (0)", "Cancer (1)"])
    logger.info("\nClassification Report:\n%s", report)

    return metrics


# ── Plotting helpers ──────────────────────────────────────────────────────────

def plot_confusion_matrix(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Final Model",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot and optionally save a confusion matrix."""
    y_pred = pipeline.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Cancer", "Cancer"],
    )
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=12)
    fig.tight_layout()

    if save_path:
        save_figure(fig, save_path)
        logger.info("Confusion matrix saved → %s", save_path)

    return fig


def plot_roc_curve(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Final Model",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot and optionally save an ROC curve."""
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_score   = roc_auc_score(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color="steelblue",
            label=f"ROC curve (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.set_title(f"ROC Curve — {model_name}", fontsize=13)
    ax.legend(loc="lower right")
    fig.tight_layout()

    if save_path:
        save_figure(fig, save_path)
        logger.info("ROC curve saved → %s", save_path)

    return fig


def plot_feature_importance(
    pipeline: Pipeline,
    top_n: int = 15,
    save_path: Path | None = None,
) -> plt.Figure:
    """Extract and plot feature importances from the fitted classifier.

    Supports Random Forest / Gradient Boosting (feature_importances_)
    and Logistic Regression (coef_).

    Feature names are recovered from the ColumnTransformer so that
    one-hot-encoded dummies are correctly labelled.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline with steps 'preprocessor' and 'classifier'.
    top_n : int
        How many top features to show.
    save_path : Path, optional
        If given, save the figure here.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier   = pipeline.named_steps["classifier"]

    feature_names = list(preprocessor.get_feature_names_out())

    # Clean up names: remove transformer prefix for readability
    clean_names = [
        n.split("__", 1)[-1].replace("_", " ").title()
        for n in feature_names
    ]

    # Get importances
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
        importance_type = "Feature Importance (Gini)"
    elif hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_[0])
        importance_type = "|Coefficient| (Logistic Regression)"
    else:
        logger.warning(
            "Classifier has no feature_importances_ or coef_. "
            "Skipping feature importance plot."
        )
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Not available", ha="center", va="center")
        return fig

    # Sort descending; truncate to top_n
    indices = np.argsort(importances)[::-1][:top_n]
    top_imp   = importances[indices]
    top_names = [clean_names[i] for i in indices]

    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.45)))
    bars = ax.barh(range(len(top_names)), top_imp[::-1],
                   color="steelblue", edgecolor="white")
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=10)
    ax.set_xlabel(importance_type, fontsize=11)
    ax.set_title(f"Top-{top_n} Feature Importances", fontsize=13)
    fig.tight_layout()

    if save_path:
        save_figure(fig, save_path)
        logger.info("Feature importance plot saved → %s", save_path)

    return fig


# ── Error analysis ────────────────────────────────────────────────────────────

def error_analysis(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Analyse false positives and false negatives on the test set.

    In a medical classification context:
    * False Negatives (predict 0, true 1) are the most dangerous —
      a patient with cancer is told they are healthy.
    * False Positives (predict 1, true 0) cause unnecessary anxiety and
      follow-up tests but are less dangerous than missing a real case.

    Returns
    -------
    dict with counts and indices of FP/FN cases.
    """
    y_pred = pipeline.predict(X_test)

    y_test_arr = np.array(y_test)
    y_pred_arr = np.array(y_pred)

    fp_mask = (y_pred_arr == 1) & (y_test_arr == 0)
    fn_mask = (y_pred_arr == 0) & (y_test_arr == 1)
    tp_mask = (y_pred_arr == 1) & (y_test_arr == 1)
    tn_mask = (y_pred_arr == 0) & (y_test_arr == 0)

    result = {
        "true_positives":   int(tp_mask.sum()),
        "true_negatives":   int(tn_mask.sum()),
        "false_positives":  int(fp_mask.sum()),
        "false_negatives":  int(fn_mask.sum()),
        "fp_rate":          float(fp_mask.sum() / max(1, (y_test_arr == 0).sum())),
        "fn_rate":          float(fn_mask.sum() / max(1, (y_test_arr == 1).sum())),
    }

    logger.info("Error Analysis:")
    logger.info("  True  Positives : %d", result["true_positives"])
    logger.info("  True  Negatives : %d", result["true_negatives"])
    logger.info("  False Positives : %d  (FP rate: %.3f)",
                result["false_positives"], result["fp_rate"])
    logger.info("  False Negatives : %d  (FN rate: %.3f)",
                result["false_negatives"], result["fn_rate"])
    logger.info(
        "  In a screening context, %d patient(s) with cancer would be "
        "missed by this model (false negatives).", result["false_negatives"]
    )

    return result


# ── Comparison table ──────────────────────────────────────────────────────────

def build_comparison_table(
    cv_results: pd.DataFrame,
    test_results: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Merge CV results with held-out test results into one comparison table.

    Parameters
    ----------
    cv_results : pd.DataFrame
        Output of train.run_baseline_comparison — one row per model.
    test_results : dict
        {model_name: {accuracy, precision, recall, f1, roc_auc}}

    Returns
    -------
    pd.DataFrame
        Combined table suitable for display / saving as CSV.
    """
    rows = []
    for _, row in cv_results.iterrows():
        name = row["Model"]
        test = test_results.get(name, {})
        rows.append({
            "Model":            name,
            "CV Accuracy":      f"{row['cv_accuracy_mean']:.3f} ± {row['cv_accuracy_std']:.3f}",
            "CV Precision":     f"{row['cv_precision_mean']:.3f}",
            "CV Recall":        f"{row['cv_recall_mean']:.3f}",
            "CV F1":            f"{row['cv_f1_mean']:.3f}",
            "CV ROC-AUC":       f"{row['cv_roc_auc_mean']:.3f}",
            "Test Accuracy":    f"{test.get('accuracy', float('nan')):.3f}",
            "Test F1":          f"{test.get('f1',       float('nan')):.3f}",
            "Test ROC-AUC":     f"{test.get('roc_auc',  float('nan')):.3f}",
        })
    return pd.DataFrame(rows)
