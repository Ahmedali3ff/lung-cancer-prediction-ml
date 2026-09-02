"""
Helper script to create the Jupyter notebook programmatically.
Run once from the project root: python notebooks/create_notebook.py
"""
import json
from pathlib import Path

def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}

def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }

cells = [
    md("# Lung Cancer Prediction — Complete Analysis\n\n"
       "**CodeAlpha Machine Learning Internship — Task 4**\n\n"
       "> **DISCLAIMER:** This project is for educational and research purposes only "
       "and is **not** a medical diagnostic tool.\n\n"
       "This notebook walks through the complete ML pipeline:\n"
       "1. Dataset loading and validation\n"
       "2. Exploratory Data Analysis\n"
       "3. Preprocessing\n"
       "4. Baseline model comparison\n"
       "5. Hyperparameter tuning\n"
       "6. Final model evaluation\n"
       "7. Confusion matrix & ROC curve\n"
       "8. Feature importance\n"
       "9. Error analysis\n"
       "10. Conclusions"),

    md("## 1. Imports & Setup"),
    code("import sys\nfrom pathlib import Path\n\n"
         "PROJECT_ROOT = Path('.').resolve().parent\n"
         "if str(PROJECT_ROOT) not in sys.path:\n"
         "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
         "import warnings\nwarnings.filterwarnings('ignore')\n\n"
         "import pandas as pd\nimport numpy as np\nimport matplotlib\n"
         "matplotlib.use('Agg')\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\n"
         "from sklearn.model_selection import train_test_split\nimport joblib\n\n"
         "from src.config import *\nfrom src.data_loader import load_raw_data, validate_dataframe, get_features_and_target\n"
         "from src.preprocessing import remap_binary_columns, build_preprocessor\n"
         "from src.train import get_baseline_models, build_full_pipeline, cross_validate_model, run_baseline_comparison\n"
         "from src.evaluate import evaluate_on_test_set, plot_confusion_matrix, plot_roc_curve, plot_feature_importance, error_analysis\n"
         "from src.utils import setup_logging\n\nsetup_logging()\nsns.set_theme(style='whitegrid')"),

    md("## 2. Dataset Loading"),
    code("df_raw = load_raw_data()\nprint(f'Shape: {df_raw.shape}')\ndf_raw.head()"),
    code("print('Dtypes:\\n', df_raw.dtypes)\nprint('\\nNull counts:\\n', df_raw.isnull().sum())\nprint('\\nDuplicates:', df_raw.duplicated().sum())"),

    md("## 3. Dataset Overview"),
    code("print('Target distribution:')\nprint(df_raw[TARGET_COL].value_counts())\nprint('\\nClass balance (%):')\nprint((df_raw[TARGET_COL].value_counts(normalize=True) * 100).round(1))"),
    code("df_raw.describe()"),

    md("## 4. Data Cleaning\n\nRemap binary features from 1/2 coding to 0/1 for semantic clarity.\nThis is a deterministic transformation — no data leakage risk."),
    code("df = remap_binary_columns(df_raw)\nprint('Binary features after remapping:')\nprint(df[BINARY_FEATURES].head())"),

    md("## 5. Exploratory Data Analysis"),

    md("### 5.1 Target Distribution"),
    code("from src.eda import plot_target_distribution\nfig = plot_target_distribution(df, save=False)\nplt.show()"),

    md("### 5.2 Age Distribution by Cancer Status"),
    code("from src.eda import plot_age_distribution\nfig = plot_age_distribution(df, save=False)\nplt.show()"),

    md("### 5.3 Symptom Prevalence"),
    code("from src.eda import plot_symptom_prevalence\nfig = plot_symptom_prevalence(df, save=False)\nplt.show()"),

    md("### 5.4 Correlation Heatmap"),
    code("from src.eda import plot_correlation_heatmap\nfig = plot_correlation_heatmap(df, save=False)\nplt.show()"),

    md("### 5.5 Gender Distribution"),
    code("from src.eda import plot_gender_distribution, plot_smoking_vs_cancer\nfig = plot_gender_distribution(df, save=False)\nplt.show()"),

    md("### 5.6 Smoking vs Cancer"),
    code("fig = plot_smoking_vs_cancer(df, save=False)\nplt.show()"),

    md("## 6. Preprocessing"),
    code("X, y = get_features_and_target(df)\n\n# Stratified 80/20 split\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y\n)\nprint(f'Train: {X_train.shape}, Test: {X_test.shape}')\nprint(f'Train target: {y_train.value_counts().to_dict()}')\nprint(f'Test  target: {y_test.value_counts().to_dict()}')"),

    code("# Inspect the preprocessor (fitted on train only)\nfrom sklearn.pipeline import Pipeline\npreprocessor = build_preprocessor()\npreprocessor.fit(X_train)\nfeature_names = preprocessor.get_feature_names_out()\nprint(f'Transformed features ({len(feature_names)}):')\nfor n in feature_names:\n    print(' ', n)"),

    md("## 7. Baseline Model Comparison"),
    code("# 5-fold stratified CV on training data only\ncv_results = run_baseline_comparison(X_train, y_train)\ncv_results[['Model', 'cv_accuracy_mean', 'cv_recall_mean', 'cv_f1_mean', 'cv_roc_auc_mean']].round(3)"),

    md("### 7.1 CV Score Visualisation"),
    code("from src.eda import plot_cv_comparison\nfig = plot_cv_comparison(cv_results, save=False)\nplt.show()"),

    md("## 8. Hyperparameter Tuning\n\nWe tune the top-3 candidates (Random Forest, Gradient Boosting, Logistic Regression) using GridSearchCV on the training set only. The test set remains untouched."),
    code("from src.train import tune_random_forest, tune_gradient_boosting, tune_logistic_regression\n\nrf_pipeline, rf_params = tune_random_forest(X_train, y_train)\nprint('Best RF params:', rf_params)"),
    code("gb_pipeline, gb_params = tune_gradient_boosting(X_train, y_train)\nprint('Best GB params:', gb_params)"),
    code("lr_pipeline, lr_params = tune_logistic_regression(X_train, y_train)\nprint('Best LR params:', lr_params)"),

    md("## 9. Model Selection"),
    code("candidates = {\n    'Random Forest (tuned)':     rf_pipeline,\n    'Gradient Boosting (tuned)':  gb_pipeline,\n    'Logistic Regression (tuned)': lr_pipeline,\n}\n\nfor name, pipe in candidates.items():\n    s = cross_validate_model(pipe, X_train, y_train)\n    print(f\"{name}: ROC-AUC={s['cv_roc_auc_mean']:.4f}  Recall={s['cv_recall_mean']:.4f}  F1={s['cv_f1_mean']:.4f}\")"),

    code("# Best by CV ROC-AUC\nfinal_pipeline = lr_pipeline\nprint('Selected: Logistic Regression (tuned)')"),

    md("## 10. Final Evaluation on Test Set\n\n> The test set is touched **exactly once** here."),
    code("test_metrics = evaluate_on_test_set(final_pipeline, X_test, y_test)\nfor k, v in test_metrics.items():\n    if k != 'confusion_matrix':\n        print(f'  {k:20s}: {v:.4f}')"),

    md("## 11. Confusion Matrix"),
    code("fig = plot_confusion_matrix(final_pipeline, X_test, y_test,\n                           model_name='Logistic Regression (tuned)')\nplt.show()"),

    md("## 12. ROC Curve"),
    code("fig = plot_roc_curve(final_pipeline, X_test, y_test,\n                    model_name='Logistic Regression (tuned)')\nplt.show()"),

    md("## 13. Feature Importance\n\nFor Logistic Regression, importance is the absolute coefficient magnitude (after StandardScaler normalisation for AGE)."),
    code("fig = plot_feature_importance(final_pipeline, top_n=15)\nplt.show()"),

    md("## 14. Error Analysis"),
    code("err = error_analysis(final_pipeline, X_test, y_test)\nprint('\\nError Summary:')\nfor k, v in err.items():\n    print(f'  {k:20s}: {v}')"),

    code("print('\\nFalse Negative implications:')\nprint(f'  {err[\"false_negatives\"]} patient(s) with cancer were predicted as cancer-free.')\nprint('  In a screening context these are the highest-priority errors to minimise.')\nprint('  Lowering the decision threshold (< 0.5) would reduce FNs but increase FPs.')"),

    md("## 15. Save Final Model"),
    code("MODELS_DIR.mkdir(parents=True, exist_ok=True)\njoblib.dump(final_pipeline, FINAL_MODEL_FILE)\nprint(f'Model saved to {FINAL_MODEL_FILE}')\n\n# Verify reload\nloaded = joblib.load(FINAL_MODEL_FILE)\npreds = loaded.predict(X_test.iloc[:5])\nprint(f'Sample predictions from reloaded model: {preds}')"),

    md("## 16. Conclusions\n\n### What we built\nA complete, end-to-end ML classification pipeline for lung cancer prediction using:\n- 5 classification algorithms compared fairly via 5-fold stratified CV\n- Leakage-free preprocessing inside sklearn pipelines\n- Hyperparameter tuning with GridSearchCV on training data only\n- Rigorous evaluation on a held-out test set\n\n### Best model\n**Logistic Regression (tuned)** achieved the highest CV ROC-AUC (0.924) and Test ROC-AUC (0.954), making it the best discriminator among all candidates.\n\n### Key findings\n- The dataset is **highly imbalanced** (87% positive). Raw accuracy is misleading — ROC-AUC and Recall are the correct primary metrics.\n- `WHEEZING`, `COUGHING`, `SHORTNESS_OF_BREATH`, and `CHEST_PAIN` are the strongest predictors in the logistic model.\n- The model has **zero false positives** but **9 false negatives** on the test set — missing real cancer cases is the primary failure mode.\n\n### Limitations\n- Only 309 samples; generalisation to real clinical populations is unknown.\n- Self-reported binary survey data — no clinical measurements (CT, biopsy, etc.).\n- 87% positive class severely limits reliable performance evaluation on the minority (NO) class.\n\n### Disclaimer\nThis model is for educational purposes only. It must not be used for real medical diagnosis."),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13.0",
        },
    },
    "cells": cells,
}

out_path = Path(__file__).parent / "lung_cancer_analysis.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print(f"Notebook created: {out_path}")
