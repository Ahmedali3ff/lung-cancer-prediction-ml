"""
eda.py — Exploratory Data Analysis and visualisation.

Every figure answers a specific question and is saved to reports/figures/.
Figures are generated using matplotlib/seaborn with the Agg backend so
the code runs safely in non-interactive environments (CI, scripts).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TARGET_COL, BINARY_FEATURES
from src.utils import save_figure

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)


# ── 1. Target distribution ─────────────────────────────────────────────────

def plot_target_distribution(
    df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Bar chart of class counts (YES / NO lung cancer).

    Question answered: Is the dataset class-imbalanced?
    """
    counts = df[TARGET_COL].map({1: "Cancer (YES)", 0: "No Cancer (NO)"}).value_counts()
    pcts   = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=["#e05c5c", "#5c9be0"], edgecolor="white", width=0.5)
    for bar, pct in zip(bars, pcts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 3,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=11)
    ax.set_title("Target Class Distribution", fontsize=13)
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()

    if save:
        save_figure(fig, FIGURES_DIR / "target_distribution.png")
    return fig


# ── 2. Age distribution by class ──────────────────────────────────────────

def plot_age_distribution(
    df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """KDE + histogram of AGE split by cancer class.

    Question answered: Do older patients appear more frequently in the
    cancer-positive group?
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, colour in [(1, "#e05c5c"), (0, "#5c9be0")]:
        subset = df.loc[df[TARGET_COL] == label, "AGE"]
        name = "Cancer" if label == 1 else "No Cancer"
        ax.hist(subset, bins=15, alpha=0.45, color=colour, label=name,
                density=True, edgecolor="white")
        subset.plot.kde(ax=ax, color=colour, lw=2)
    ax.set_title("Age Distribution by Cancer Status", fontsize=13)
    ax.set_xlabel("Age")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()

    if save:
        save_figure(fig, FIGURES_DIR / "age_distribution_by_class.png")
    return fig


# ── 3. Binary symptom prevalence ──────────────────────────────────────────

def plot_symptom_prevalence(
    df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Horizontal bar chart: proportion of YES (=1) for each binary symptom,
    split by cancer class.

    Question answered: Which symptoms are most predictive of cancer?
    """
    # In the preprocessed df (after remap_binary_columns), 1=symptom present, 0=absent
    cancer_pos = df[df[TARGET_COL] == 1]
    cancer_neg = df[df[TARGET_COL] == 0]

    features = [c for c in BINARY_FEATURES if c in df.columns]
    pos_rates = [cancer_pos[f].mean() for f in features]
    neg_rates = [cancer_neg[f].mean() for f in features]

    y = np.arange(len(features))
    height = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(y + height / 2, pos_rates, height, label="Cancer",
            color="#e05c5c", alpha=0.85)
    ax.barh(y - height / 2, neg_rates, height, label="No Cancer",
            color="#5c9be0", alpha=0.85)
    ax.set_yticks(y)
    clean = [f.replace("_", " ").title() for f in features]
    ax.set_yticklabels(clean, fontsize=9)
    ax.set_xlabel("Proportion with symptom present")
    ax.set_title("Symptom Prevalence by Cancer Status", fontsize=13)
    ax.legend()
    fig.tight_layout()

    if save:
        save_figure(fig, FIGURES_DIR / "symptom_prevalence.png")
    return fig


# ── 4. Correlation heatmap ─────────────────────────────────────────────────

def plot_correlation_heatmap(
    df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Pearson correlation heatmap for numeric/binary columns.

    Question answered: Are any features strongly correlated with each
    other or with the target (potential multicollinearity)?
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))  # upper triangle mask
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        linewidths=0.3, ax=ax,
        annot_kws={"size": 7},
    )
    # Shorten tick labels
    short = [c.replace("_", "\n") for c in corr.columns]
    ax.set_xticklabels(short, fontsize=7, rotation=45, ha="right")
    ax.set_yticklabels(short, fontsize=7, rotation=0)
    ax.set_title("Feature Correlation Matrix", fontsize=13)
    fig.tight_layout()

    if save:
        save_figure(fig, FIGURES_DIR / "correlation_heatmap.png")
    return fig


# ── 5. Gender split by class ──────────────────────────────────────────────

def plot_gender_distribution(
    df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Stacked bar: gender × cancer class.

    Question answered: Is there a gender imbalance in the dataset or
    in cancer prevalence by gender?
    """
    ct = pd.crosstab(df["GENDER"], df[TARGET_COL])
    ct.columns = ["No Cancer", "Cancer"]

    fig, ax = plt.subplots(figsize=(5, 4))
    ct.plot(kind="bar", ax=ax, color=["#5c9be0", "#e05c5c"],
            edgecolor="white", width=0.5)
    ax.set_title("Gender vs Cancer Status", fontsize=13)
    ax.set_xlabel("Gender")
    ax.set_ylabel("Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend()
    fig.tight_layout()

    if save:
        save_figure(fig, FIGURES_DIR / "gender_distribution.png")
    return fig


# ── 6. Model CV score comparison ──────────────────────────────────────────

def plot_cv_comparison(
    cv_results: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Grouped bar chart comparing CV metrics across all models.

    Question answered: Which model performs best across Recall, F1,
    and ROC-AUC?
    """
    models  = cv_results["Model"]
    metrics = {
        "Accuracy":  cv_results["cv_accuracy_mean"],
        "Recall":    cv_results["cv_recall_mean"],
        "F1":        cv_results["cv_f1_mean"],
        "ROC-AUC":   cv_results["cv_roc_auc_mean"],
    }

    x     = np.arange(len(models))
    width = 0.18
    colours = ["#5c9be0", "#e05c5c", "#5cbf6e", "#e0a35c"]

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (metric, values) in enumerate(metrics.items()):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, values, width,
                      label=metric, color=colours[i], alpha=0.87,
                      edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Cross-Validation Metric Comparison (all models)", fontsize=13)
    ax.legend(loc="lower right")
    ax.axhline(0.8, color="gray", linestyle="--", lw=0.8)
    fig.tight_layout()

    if save:
        save_figure(fig, FIGURES_DIR / "cv_model_comparison.png")
    return fig


# ── 7. Smoking × Cancer ───────────────────────────────────────────────────

def plot_smoking_vs_cancer(
    df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Grouped bar of smoking status vs cancer diagnosis.

    Question answered: Is smoking associated with higher cancer rates?
    (Note: this is correlation, not causation.)
    """
    if "SMOKING" not in df.columns:
        return plt.figure()

    ct = pd.crosstab(df["SMOKING"], df[TARGET_COL])
    ct.columns = ["No Cancer", "Cancer"]
    ct.index   = ["Non-Smoker / Light" if v == 0 else "Smoker" for v in ct.index]

    fig, ax = plt.subplots(figsize=(5, 4))
    ct.plot(kind="bar", ax=ax, color=["#5c9be0", "#e05c5c"],
            edgecolor="white", width=0.5)
    ax.set_title("Smoking Status vs Cancer Diagnosis", fontsize=13)
    ax.set_xlabel("Smoking")
    ax.set_ylabel("Count")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.legend()
    fig.tight_layout()

    if save:
        save_figure(fig, FIGURES_DIR / "smoking_vs_cancer.png")
    return fig


# ── Orchestrator ──────────────────────────────────────────────────────────

def run_full_eda(df: pd.DataFrame) -> None:
    """Execute all EDA steps and save every figure."""
    logger.info("Running EDA — saving figures to %s", FIGURES_DIR)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_target_distribution(df)
    plot_age_distribution(df)
    plot_symptom_prevalence(df)
    plot_correlation_heatmap(df)
    plot_gender_distribution(df)
    plot_smoking_vs_cancer(df)

    logger.info("EDA figures saved.")
