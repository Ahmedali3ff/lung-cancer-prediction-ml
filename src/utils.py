"""
utils.py — Shared utility helpers used across the project.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for scripts & CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger to stdout with a clean format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def save_json(data: dict[str, Any], filepath: Path) -> None:
    """Serialise *data* to a JSON file, creating parent dirs as needed."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=_json_default)


def load_json(filepath: Path) -> dict[str, Any]:
    """Load a JSON file and return its contents as a dict."""
    with open(filepath, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_figure(fig: plt.Figure, filepath: Path, dpi: int = 150) -> None:
    """Save a matplotlib figure; create parent dirs if needed."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _json_default(obj: Any) -> Any:
    """JSON serialisation helper for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")


def print_section(title: str, width: int = 60) -> None:
    """Print a clearly visible section header to stdout."""
    bar = "─" * width
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def dataframe_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy summary DataFrame (dtype, non-null count, null %, unique)."""
    summary = pd.DataFrame({
        "dtype":    df.dtypes,
        "non_null": df.notna().sum(),
        "null_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(),
    })
    return summary
