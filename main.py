"""
main.py — End-to-end orchestrator for the Lung Cancer Prediction project.

Run from the repository root:
    python main.py

Pipeline stages executed in order
----------------------------------
1.  Load raw data
2.  Validate integrity
3.  Remap binary features (1/2 → 0/1)
4.  EDA — save all figures
5.  Train/test split (stratified, 80/20)
6.  Baseline model comparison (5-fold stratified CV)
7.  Hyperparameter tuning for top-2 models (RF + GB)
8.  Select best model by CV ROC-AUC
9.  Final test-set evaluation (test set touched once, here)
10. Save confusion matrix, ROC curve, feature importance
11. Error analysis
12. Save final pipeline with joblib
13. Build and save model comparison table
"""

import logging
import sys
from pathlib import Path

# ── Ensure project root is on sys.path when running from any location ────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CV_FOLDS,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    FINAL_METRICS_FILE,
    FINAL_MODEL_FILE,
    METRICS_DIR,
    METRICS_FILE,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_loader import get_features_and_target, load_raw_data, validate_dataframe
from src.eda import plot_cv_comparison, run_full_eda
from src.evaluate import (
    build_comparison_table,
    error_analysis,
    evaluate_on_test_set,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
)
from src.preprocessing import remap_binary_columns
from src.train import (
    build_full_pipeline,
    cross_validate_model,
    get_baseline_models,
    run_baseline_comparison,
    tune_gradient_boosting,
    tune_logistic_regression,
    tune_random_forest,
)
from src.utils import print_section, save_json, setup_logging

# ── Logging ──────────────────────────────────────────────────────────────────
setup_logging(logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    # ── 1. Load data ──────────────────────────────────────────────────────
    print_section("1 · Loading Data")
    df_raw = load_raw_data()

    # ── 2. Validate ───────────────────────────────────────────────────────
    print_section("2 · Validating Dataset")
    validate_dataframe(df_raw)

    # Basic stats to stdout
    logger.info("Shape     : %s", df_raw.shape)
    logger.info("Columns   : %s", list(df_raw.columns))
    logger.info("Dtypes    :\n%s", df_raw.dtypes)
    logger.info("Null count:\n%s", df_raw.isnull().sum())
    logger.info("Duplicates: %d", df_raw.duplicated().sum())
    logger.info("Target distribution:\n%s",
                df_raw[TARGET_COL].value_counts().to_dict())

    # ── 3. Remap binary features (1/2 → 0/1) ────────────────────────────
    print_section("3 · Remapping Binary Features")
    df = remap_binary_columns(df_raw)

    # Save processed snapshot
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    processed_path = DATA_PROCESSED_DIR / "lung_cancer_processed.csv"
    df.to_csv(processed_path, index=False)
    logger.info("Processed dataset saved → %s", processed_path)

    # ── 4. EDA ────────────────────────────────────────────────────────────
    print_section("4 · Exploratory Data Analysis")
    run_full_eda(df)

    # ── 5. Train/test split ───────────────────────────────────────────────
    print_section("5 · Train / Test Split")
    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    logger.info("Train size: %d  |  Test size: %d", len(X_train), len(X_test))
    logger.info("Train target dist: %s", y_train.value_counts().to_dict())
    logger.info("Test  target dist: %s", y_test.value_counts().to_dict())

    # ── 6. Baseline cross-validation ─────────────────────────────────────
    print_section("6 · Baseline Model Comparison (CV)")
    cv_results = run_baseline_comparison(X_train, y_train)
    logger.info("\nCV Results:\n%s",
                cv_results[[
                    "Model",
                    "cv_accuracy_mean", "cv_recall_mean",
                    "cv_f1_mean", "cv_roc_auc_mean"
                ]].to_string(index=False))

    # ── 7. Hyperparameter tuning ──────────────────────────────────────────
    print_section("7 · Hyperparameter Tuning")
    rf_pipeline,  rf_params  = tune_random_forest(X_train, y_train)
    gb_pipeline,  gb_params  = tune_gradient_boosting(X_train, y_train)
    lr_pipeline,  lr_params  = tune_logistic_regression(X_train, y_train)

    # Get tuned CV scores for each
    tuned_candidates = {
        "Random Forest (tuned)":    rf_pipeline,
        "Gradient Boosting (tuned)": gb_pipeline,
        "Logistic Regression (tuned)": lr_pipeline,
    }
    tuned_cv: dict[str, dict] = {}
    for name, pipe in tuned_candidates.items():
        scores = cross_validate_model(pipe, X_train, y_train)
        tuned_cv[name] = scores
        logger.info(
            "%s → ROC-AUC=%.4f  Recall=%.4f  F1=%.4f",
            name,
            scores["cv_roc_auc_mean"],
            scores["cv_recall_mean"],
            scores["cv_f1_mean"],
        )

    # ── 8. Select best model (by CV ROC-AUC, secondary: Recall) ──────────
    print_section("8 · Model Selection")
    best_name = max(
        tuned_candidates.keys(),
        key=lambda n: (
            tuned_cv[n]["cv_roc_auc_mean"],
            tuned_cv[n]["cv_recall_mean"],
        ),
    )
    final_pipeline = tuned_candidates[best_name]
    logger.info("Selected final model: %s", best_name)
    logger.info(
        "  CV ROC-AUC = %.4f  |  CV Recall = %.4f  |  CV F1 = %.4f",
        tuned_cv[best_name]["cv_roc_auc_mean"],
        tuned_cv[best_name]["cv_recall_mean"],
        tuned_cv[best_name]["cv_f1_mean"],
    )

    # ── 9. Final test-set evaluation ─────────────────────────────────────
    print_section("9 · Final Test-Set Evaluation")
    test_metrics = evaluate_on_test_set(final_pipeline, X_test, y_test)

    # Also evaluate every baseline on test set (for comparison table)
    test_results: dict[str, dict] = {}
    for name, estimator in get_baseline_models().items():
        pipe = build_full_pipeline(estimator)
        pipe.fit(X_train, y_train)
        m = evaluate_on_test_set(pipe, X_test, y_test)
        test_results[name] = m

    # ── 10. Save figures ──────────────────────────────────────────────────
    print_section("10 · Saving Figures")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_confusion_matrix(
        final_pipeline, X_test, y_test,
        model_name=best_name,
        save_path=FIGURES_DIR / "confusion_matrix_final.png",
    )
    plot_roc_curve(
        final_pipeline, X_test, y_test,
        model_name=best_name,
        save_path=FIGURES_DIR / "roc_curve_final.png",
    )
    plot_feature_importance(
        final_pipeline,
        top_n=15,
        save_path=FIGURES_DIR / "feature_importance_final.png",
    )
    plot_cv_comparison(cv_results, save=True)

    # ── 11. Error analysis ────────────────────────────────────────────────
    print_section("11 · Error Analysis")
    err = error_analysis(final_pipeline, X_test, y_test)

    # ── 12. Save model ────────────────────────────────────────────────────
    print_section("12 · Saving Final Model")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, FINAL_MODEL_FILE)
    logger.info("Final pipeline saved → %s", FINAL_MODEL_FILE)

    # Verify reload
    loaded = joblib.load(FINAL_MODEL_FILE)
    sample_pred = loaded.predict(X_test.iloc[:3])
    logger.info("Reload test — first 3 predictions: %s", sample_pred.tolist())

    # ── 13. Save metrics ──────────────────────────────────────────────────
    print_section("13 · Saving Metrics")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Build comparison table
    comparison_df = build_comparison_table(cv_results, test_results)
    comparison_df.to_csv(METRICS_FILE, index=False)
    logger.info("Comparison table saved → %s", METRICS_FILE)

    # Save final model metrics as JSON
    final_record = {
        "model_name":   best_name,
        "test_metrics": {k: v for k, v in test_metrics.items()
                         if k != "confusion_matrix"},
        "cv_metrics":   tuned_cv[best_name],
        "error_analysis": err,
        "best_params":  (
            rf_params  if "Random Forest"    in best_name else
            gb_params  if "Gradient"         in best_name else
            lr_params
        ),
    }
    save_json(final_record, FINAL_METRICS_FILE)
    logger.info("Final metrics saved → %s", FINAL_METRICS_FILE)

    # ── Summary ───────────────────────────────────────────────────────────
    print_section("COMPLETE — Final Results Summary")
    print(f"\n  Best Model     : {best_name}")
    print(f"  Test Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"  Test Precision : {test_metrics['precision']:.4f}")
    print(f"  Test Recall    : {test_metrics['recall']:.4f}")
    print(f"  Test F1        : {test_metrics['f1']:.4f}")
    print(f"  Test ROC-AUC   : {test_metrics['roc_auc']:.4f}")
    print(f"\n  False Negatives: {err['false_negatives']}  (missed cancer cases)")
    print(f"  False Positives: {err['false_positives']}  (unnecessary alarms)")
    print(f"\n  Model saved to : {FINAL_MODEL_FILE}")
    print()


if __name__ == "__main__":
    main()
