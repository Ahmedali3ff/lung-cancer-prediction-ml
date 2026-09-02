"""
preprocessing.py — Build a sklearn Pipeline / ColumnTransformer that
handles all feature transformations without leaking information from the
test set.

Dataset characteristics
-----------------------
* GENDER    → categorical string ('M'/'F') → OneHotEncoder (drop='first')
* AGE       → continuous integer → StandardScaler
* All other features → binary integers coded 1/2 → convert to 0/1 (no
  further scaling needed; they are already on the same ordinal scale and
  tree-based models do not require scaling.  For distance-based / linear
  models we remap 1/2 → 0/1 to make the encoding semantically clear.)

Why no imputation transformer?
  The dataset has zero missing values after loading.  An imputer is still
  included in the pipeline (SimpleImputer with 'most_frequent' strategy)
  as a defensive measure, but it should be a no-op on clean data.

Data-leakage prevention
-----------------------
The ColumnTransformer (and everything inside it) is fitted only on X_train
inside the training code.  It is then applied to X_test without re-fitting.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)


def remap_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remap binary features from 1/2 encoding to 0/1.

    The raw survey uses 1=No and 2=Yes for binary symptom questions.
    Remapping to 0/1 makes the encoding semantically standard and
    improves interpretability of model coefficients.

    This function is applied to the *full* DataFrame before the
    train/test split because it is a purely deterministic transformation
    (no statistics are learned from the data).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with raw binary features (values 1 or 2).

    Returns
    -------
    pd.DataFrame
        DataFrame with binary features remapped to 0/1.
    """
    df = df.copy()
    for col in BINARY_FEATURES:
        if col in df.columns:
            df[col] = df[col].map({1: 0, 2: 1})
    return df


def build_preprocessor() -> ColumnTransformer:
    """Return a ColumnTransformer with per-column-type pipelines.

    Pipeline composition
    --------------------
    numeric (AGE):
        SimpleImputer(most_frequent) → StandardScaler

    categorical (GENDER):
        SimpleImputer(most_frequent) → OneHotEncoder(drop='first',
        handle_unknown='ignore')

    binary (all symptom columns after 0/1 remapping):
        SimpleImputer(most_frequent) — no scaling; tree models and the
        0/1 range make this unnecessary, and it keeps feature importance
        interpretable.

    Returns
    -------
    ColumnTransformer
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler",  StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore",
                                  sparse_output=False)),
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num",  numeric_pipeline,     NUMERIC_FEATURES),
            ("cat",  categorical_pipeline, CATEGORICAL_FEATURES),
            ("bin",  binary_pipeline,      BINARY_FEATURES),
        ],
        remainder="drop",          # drop any unlisted columns
        verbose_feature_names_out=True,
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return the output feature names from a fitted ColumnTransformer.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        A *fitted* ColumnTransformer.

    Returns
    -------
    list[str]
        Ordered list of transformed feature names.
    """
    return list(preprocessor.get_feature_names_out())
