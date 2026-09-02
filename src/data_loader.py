"""
data_loader.py — Handles raw-data loading, column normalisation, and
basic integrity validation.

Design decisions
----------------
* Column names in the raw CSV contain trailing spaces (e.g. 'FATIGUE ')
  and spaces within names (e.g. 'CHRONIC DISEASE').  We strip and replace
  spaces with underscores so downstream code can use clean attribute names.
* GENDER is kept as a string categorical ('M'/'F').
* LUNG_CANCER is mapped to integer 0/1 for sklearn compatibility.
* No transformations that could leak information from the test set are
  performed here; that responsibility belongs to the preprocessing pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_FILE, TARGET_COL

logger = logging.getLogger(__name__)


# ── Public helpers ───────────────────────────────────────────────────────────

def load_raw_data(filepath: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load the raw survey CSV and return a cleaned DataFrame.

    Parameters
    ----------
    filepath:
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        DataFrame with normalised column names and integer target.
    """
    logger.info("Loading raw data from: %s", filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
            "Please ensure 'survey_lung_cancer.csv' is in data/raw/."
        )

    df = pd.read_csv(filepath)

    # ── Normalise column names ────────────────────────────────────────────
    df.columns = (
        df.columns
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "_", regex=True)
    )

    # ── Encode target: YES→1, NO→0 ───────────────────────────────────────
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' not found. "
            f"Available columns: {list(df.columns)}"
        )
    df[TARGET_COL] = df[TARGET_COL].str.strip().map({"YES": 1, "NO": 0})

    logger.info(
        "Loaded %d rows × %d columns. Target distribution:\n%s",
        len(df), df.shape[1],
        df[TARGET_COL].value_counts().to_dict(),
    )
    return df


def validate_dataframe(df: pd.DataFrame) -> None:
    """Run basic integrity checks and log warnings on anomalies.

    Raises
    ------
    ValueError
        If critical issues are found (missing target, wrong shape, etc.).
    """
    from src.config import BINARY_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES

    logger.info("Running data validation …")

    # Shape
    if df.shape[0] < 50:
        raise ValueError(f"Too few rows ({df.shape[0]}); expected ≥ 50.")

    # Missing target values
    n_missing_target = df[TARGET_COL].isna().sum()
    if n_missing_target > 0:
        raise ValueError(f"Target column has {n_missing_target} missing values.")

    # Check expected columns exist
    all_expected = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
    missing_cols = [c for c in all_expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    # Warn on any missing values in features
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    missing_counts = df[feature_cols].isna().sum()
    missing_cols_found = missing_counts[missing_counts > 0]
    if not missing_cols_found.empty:
        logger.warning("Missing values detected:\n%s", missing_cols_found)

    # Check for duplicate rows
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        logger.warning("%d duplicate rows detected.", n_dupes)

    # Binary feature range check (should be 1 or 2)
    for col in BINARY_FEATURES:
        if col in df.columns:
            unique_vals = set(df[col].dropna().unique())
            if not unique_vals.issubset({1, 2}):
                logger.warning(
                    "Column '%s' has unexpected values: %s", col, unique_vals
                )

    logger.info("Validation complete.")


def get_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into feature matrix X and target Series y."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y
