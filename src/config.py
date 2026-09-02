"""
Configuration module — central place for paths, seeds, and model settings.
All paths are relative to the project root so the project is portable.
"""

from pathlib import Path

# ── Project root ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Data paths ──────────────────────────────────────────────────────────────
DATA_RAW_DIR       = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_FILE      = DATA_RAW_DIR / "survey_lung_cancer.csv"
PROCESSED_DATA_FILE = DATA_PROCESSED_DIR / "lung_cancer_processed.csv"

# ── Model / artefact paths ───────────────────────────────────────────────────
MODELS_DIR         = PROJECT_ROOT / "models"
FINAL_MODEL_FILE   = MODELS_DIR / "final_pipeline.joblib"

# ── Report paths ─────────────────────────────────────────────────────────────
REPORTS_DIR        = PROJECT_ROOT / "reports"
FIGURES_DIR        = REPORTS_DIR / "figures"
METRICS_DIR        = REPORTS_DIR / "metrics"
METRICS_FILE       = METRICS_DIR / "model_comparison.csv"
FINAL_METRICS_FILE = METRICS_DIR / "final_model_metrics.json"

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_STATE = 42

# ── Train / test split ───────────────────────────────────────────────────────
TEST_SIZE = 0.20

# ── Cross-validation ─────────────────────────────────────────────────────────
CV_FOLDS = 5

# ── Target column ────────────────────────────────────────────────────────────
TARGET_COL = "LUNG_CANCER"

# ── Feature groups ───────────────────────────────────────────────────────────
# AGE is the only truly continuous numeric feature.
# All others are binary-coded integers (1 or 2) or categorical (GENDER).
NUMERIC_FEATURES    = ["AGE"]
CATEGORICAL_FEATURES = ["GENDER"]
# Binary features are kept as integers; no further encoding needed.
BINARY_FEATURES = [
    "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE",
    "CHRONIC_DISEASE", "FATIGUE", "ALLERGY", "WHEEZING",
    "ALCOHOL_CONSUMING", "COUGHING", "SHORTNESS_OF_BREATH",
    "SWALLOWING_DIFFICULTY", "CHEST_PAIN",
]
