"""
predict.py — Simple inference script demonstrating the saved model.

Usage:
    python predict.py

The script loads the final trained pipeline from models/final_pipeline.joblib
and demonstrates predictions on a few sample patient records.

It also accepts a single command-line JSON string for custom inference:
    python predict.py '{"GENDER":"M","AGE":65,"SMOKING":1,"YELLOW_FINGERS":1,
                        "ANXIETY":0,"PEER_PRESSURE":0,"CHRONIC_DISEASE":1,
                        "FATIGUE":1,"ALLERGY":0,"WHEEZING":1,
                        "ALCOHOL_CONSUMING":1,"COUGHING":1,
                        "SHORTNESS_OF_BREATH":1,"SWALLOWING_DIFFICULTY":0,
                        "CHEST_PAIN":1}'

Note: binary features must be 0 (absent) or 1 (present).
      GENDER: 'M' or 'F'.
      AGE: integer.

DISCLAIMER: This model is for educational purposes only and must NOT be
used as a real medical diagnostic tool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FINAL_MODEL_FILE


# ── Sample records for demonstration ─────────────────────────────────────────
DEMO_PATIENTS = [
    {
        "GENDER": "M", "AGE": 68,
        "SMOKING": 1, "YELLOW_FINGERS": 1, "ANXIETY": 1,
        "PEER_PRESSURE": 0, "CHRONIC_DISEASE": 1, "FATIGUE": 1,
        "ALLERGY": 0, "WHEEZING": 1, "ALCOHOL_CONSUMING": 1,
        "COUGHING": 1, "SHORTNESS_OF_BREATH": 1,
        "SWALLOWING_DIFFICULTY": 1, "CHEST_PAIN": 1,
        "_note": "High-risk profile (many symptoms)",
    },
    {
        "GENDER": "F", "AGE": 35,
        "SMOKING": 0, "YELLOW_FINGERS": 0, "ANXIETY": 0,
        "PEER_PRESSURE": 0, "CHRONIC_DISEASE": 0, "FATIGUE": 0,
        "ALLERGY": 0, "WHEEZING": 0, "ALCOHOL_CONSUMING": 0,
        "COUGHING": 0, "SHORTNESS_OF_BREATH": 0,
        "SWALLOWING_DIFFICULTY": 0, "CHEST_PAIN": 0,
        "_note": "Low-risk profile (no symptoms)",
    },
    {
        "GENDER": "M", "AGE": 55,
        "SMOKING": 1, "YELLOW_FINGERS": 0, "ANXIETY": 1,
        "PEER_PRESSURE": 1, "CHRONIC_DISEASE": 0, "FATIGUE": 1,
        "ALLERGY": 1, "WHEEZING": 0, "ALCOHOL_CONSUMING": 1,
        "COUGHING": 1, "SHORTNESS_OF_BREATH": 0,
        "SWALLOWING_DIFFICULTY": 0, "CHEST_PAIN": 1,
        "_note": "Mixed-risk profile",
    },
]


def load_model(path: Path = FINAL_MODEL_FILE):
    """Load the serialised pipeline from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run `python main.py` first."
        )
    return joblib.load(path)


def predict_single(model, record: dict) -> dict:
    """Run inference on a single patient record dictionary.

    Parameters
    ----------
    model : fitted sklearn Pipeline
    record : dict with feature keys matching the training schema.

    Returns
    -------
    dict with 'prediction' (0/1) and 'probability_cancer' (float).
    """
    # Strip private keys
    clean = {k: v for k, v in record.items() if not k.startswith("_")}
    df = pd.DataFrame([clean])

    pred    = model.predict(df)[0]
    proba   = model.predict_proba(df)[0, 1]

    return {
        "prediction":         int(pred),
        "label":              "CANCER (HIGH RISK)" if pred == 1 else "NO CANCER (LOW RISK)",
        "probability_cancer": round(float(proba), 4),
    }


def main() -> None:
    print("\n" + "="*60)
    print("  Lung Cancer Prediction — Inference Demo")
    print("="*60)
    print("  DISCLAIMER: Educational use only. NOT a medical tool.")
    print("="*60 + "\n")

    model = load_model()
    print(f"Model loaded from: {FINAL_MODEL_FILE}\n")

    # CLI: single custom patient record
    if len(sys.argv) > 1:
        try:
            record = json.loads(sys.argv[1])
            result = predict_single(model, record)
            print("Custom patient record:")
            print(f"  Input  : {record}")
            print(f"  Result : {result['label']}")
            print(f"  P(cancer) = {result['probability_cancer']:.4f}")
        except (json.JSONDecodeError, Exception) as exc:
            print(f"Error parsing input: {exc}")
        return

    # Default: demo patients
    for i, patient in enumerate(DEMO_PATIENTS, 1):
        result = predict_single(model, patient)
        note   = patient.get("_note", "")
        print(f"Patient {i}  [{note}]")
        input_str = {k: v for k, v in patient.items() if not k.startswith("_")}
        print(f"  Age={input_str['AGE']}, Gender={input_str['GENDER']}, "
              f"Smoking={input_str['SMOKING']}")
        print(f"  Prediction    : {result['label']}")
        print(f"  P(cancer)     : {result['probability_cancer']:.4f}")
        print()


if __name__ == "__main__":
    main()
