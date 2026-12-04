<p align="center">
  <img src="docs/banner.svg" alt="Lung Cancer Prediction" width="100%"/>
</p>

# Lung Cancer Prediction using Machine Learning

> **CodeAlpha Machine Learning Internship — Task 4: Disease Prediction from Medical Data**

---

## Disclaimer

> **This project is for educational and research purposes only and is not a medical diagnostic tool.**
> The model was trained on a small, publicly available survey dataset and must not be used for real clinical decision-making. Always consult a qualified medical professional for any health-related questions.

---

## Overview

This project builds a complete, production-quality machine learning pipeline to predict the likelihood of lung cancer based on patient-reported symptoms and demographic data. It demonstrates every stage of an ML engineering workflow: data loading and validation, exploratory data analysis, preprocessing without data leakage, multi-model training, stratified cross-validation, hyperparameter tuning, final evaluation, feature importance analysis, error analysis, and model serialisation.

---

## Objective

Classify patients as likely to have lung cancer (1) or not (0) based on 15 features including smoking history, reported symptoms, age, and gender. The project prioritises **Recall** and **ROC-AUC** over raw accuracy because in a medical screening context, missing a cancer case (false negative) is more costly than a false alarm.

---

## Dataset

| Property             | Value                                                                 |
|----------------------|-----------------------------------------------------------------------|
| **Name**             | Survey Lung Cancer                                                    |
| **Source**           | Originally from an online lung cancer symptom survey; publicly accessible at [nateraw/lung-cancer on HuggingFace](https://huggingface.co/datasets/nateraw/lung-cancer) |
| **Rows**             | 309                                                                   |
| **Features**         | 15 (1 continuous + 1 categorical + 13 binary symptom flags)           |
| **Target**           | `LUNG_CANCER` — binary: YES (1) / NO (0)                             |
| **Class distribution** | 270 positive (87.4%) · 39 negative (12.6%) — significant imbalance |
| **Missing values**   | None                                                                  |
| **Duplicate rows**   | 33 (logged as a warning; not dropped since they may be genuine repeat surveys) |
| **License**          | Public domain / open access                                           |

### Features

| Feature               | Type        | Description                                    |
|-----------------------|-------------|------------------------------------------------|
| GENDER                | Categorical | M / F                                          |
| AGE                   | Continuous  | Patient age in years                           |
| SMOKING               | Binary      | Smoking status (0 = no, 1 = yes)               |
| YELLOW_FINGERS        | Binary      | Yellow-stained fingers                         |
| ANXIETY               | Binary      | Anxiety reported                               |
| PEER_PRESSURE         | Binary      | Peer pressure to smoke                         |
| CHRONIC_DISEASE       | Binary      | Chronic illness present                        |
| FATIGUE               | Binary      | Fatigue reported                               |
| ALLERGY               | Binary      | Allergy reported                               |
| WHEEZING              | Binary      | Wheezing reported                              |
| ALCOHOL_CONSUMING     | Binary      | Regular alcohol consumption                    |
| COUGHING              | Binary      | Persistent coughing                            |
| SHORTNESS_OF_BREATH   | Binary      | Shortness of breath                            |
| SWALLOWING_DIFFICULTY | Binary      | Difficulty swallowing                          |
| CHEST_PAIN            | Binary      | Chest pain reported                            |

---

## Technologies

| Library          | Version  | Purpose                         |
|------------------|----------|---------------------------------|
| Python           | 3.13     | Language                        |
| scikit-learn     | 1.9.0    | ML models, pipelines, metrics   |
| pandas           | 3.0.5    | Data manipulation               |
| numpy            | 2.5.2    | Numerical operations            |
| matplotlib       | 3.11.1   | Visualisation                   |
| seaborn          | 0.13.2   | Statistical visualisation       |
| joblib           | 1.6.0    | Model serialisation             |
| pytest           | 9.1.1    | Automated testing               |
| Jupyter          | —        | Notebook interface              |

---

## Methodology

```
Raw CSV
  │
  ├─ Column normalisation (strip/uppercase/underscore)
  ├─ Target encoding (YES→1, NO→0)
  ├─ Data validation (shape, nulls, duplicates, range checks)
  ├─ Binary feature remap (1/2 → 0/1)
  │
  ├─ EDA (7 figures saved to reports/figures/)
  │
  ├─ Stratified Train/Test split (80/20, random_state=42)
  │
  ├─ ColumnTransformer (fitted on train only):
  │     AGE         → SimpleImputer → StandardScaler
  │     GENDER      → SimpleImputer → OneHotEncoder(drop='first')
  │     Binary cols → SimpleImputer (no further scaling)
  │
  ├─ Baseline comparison: 5 models × 5-fold stratified CV
  ├─ Hyperparameter tuning: GridSearchCV (RF, GB, LR) on train only
  ├─ Model selection: best CV ROC-AUC (tiebreak: Recall)
  │
  └─ Final evaluation on held-out test set (touched once)
       Metrics saved → reports/metrics/
       Figures saved → reports/figures/
       Model saved  → models/final_pipeline.joblib
```

**Data leakage prevention**: The `ColumnTransformer` (StandardScaler, OneHotEncoder, SimpleImputer) is fitted exclusively on `X_train` and then applied to `X_test` via `pipeline.transform()` — never re-fitted on test data.

**Class imbalance handling**: `class_weight='balanced'` is used for Logistic Regression, Decision Tree, Random Forest, and SVM. Gradient Boosting uses the default; the imbalance is mild enough (87/13) that balanced weighting did not consistently improve ROC-AUC for GB.

---

## Models

Five classification algorithms were evaluated:

1. **Logistic Regression** — linear baseline with L2 regularisation
2. **Decision Tree** — interpretable non-linear baseline
3. **Random Forest** — ensemble of 200 trees
4. **Gradient Boosting** — sequential boosting ensemble
5. **SVM (Calibrated)** — support vector machine with probability calibration

---

## Evaluation

### Baseline Cross-Validation Results (5-fold Stratified CV)

| Model               | CV Accuracy     | CV Precision | CV Recall | CV F1  | CV ROC-AUC |
|---------------------|-----------------|--------------|-----------|--------|------------|
| Logistic Regression | 0.846 ± 0.030   | 0.959        | 0.861     | 0.907  | **0.924**  |
| Decision Tree       | 0.870 ± 0.033   | 0.931        | 0.922     | 0.925  | 0.716      |
| Random Forest       | 0.899 ± 0.044   | 0.940        | 0.944     | 0.942  | 0.866      |
| Gradient Boosting   | 0.891 ± 0.032   | 0.924        | 0.954     | 0.938  | 0.817      |
| SVM                 | 0.866 ± 0.039   | 0.942        | 0.903     | 0.922  | 0.882      |

### Full Comparison Table (CV + Test Set)

| Model               | CV Accuracy   | CV Recall | CV F1 | CV ROC-AUC | Test Accuracy | Test F1 | Test ROC-AUC |
|---------------------|---------------|-----------|-------|------------|---------------|---------|--------------|
| Logistic Regression | 0.846 ± 0.030 | 0.861     | 0.907 | 0.924      | 0.855         | 0.909   | 0.954        |
| Decision Tree       | 0.870 ± 0.033 | 0.922     | 0.925 | 0.716      | 0.903         | 0.943   | 0.838        |
| Random Forest       | 0.899 ± 0.044 | 0.944     | 0.942 | 0.866      | 0.887         | 0.933   | 0.948        |
| Gradient Boosting   | 0.891 ± 0.032 | 0.954     | 0.938 | 0.817      | 0.871         | 0.926   | 0.900        |
| SVM                 | 0.866 ± 0.039 | 0.903     | 0.922 | 0.882      | 0.871         | 0.922   | 0.949        |

---

## Best Model

**Logistic Regression (tuned, C=1.0, solver=lbfgs)**

Selected because it achieved the **highest CV ROC-AUC (0.924)** across all five models — the primary selection criterion for a medical classification problem. ROC-AUC measures a model's discrimination ability across all decision thresholds, making it the most informative single metric when class imbalance is present.

Although Random Forest had higher CV Accuracy and F1, its CV ROC-AUC (0.866) was notably lower, indicating weaker ranking ability. A model that looks "accurate" on a heavily imbalanced set may simply be predicting the majority class.

Logistic Regression also benefits from interpretable coefficients, making it easier to understand which features drive the prediction.

---

## Results (Final Model — Test Set, touched once)

| Metric     | Value  |
|------------|--------|
| Accuracy   | 0.8548 |
| Precision  | 1.0000 |
| Recall     | 0.8333 |
| F1-Score   | 0.9091 |
| ROC-AUC    | **0.9537** |

**Error Analysis:**

| Type              | Count | Rate   |
|-------------------|-------|--------|
| True Positives    | 45    | —      |
| True Negatives    | 8     | —      |
| False Positives   | 0     | 0.000  |
| **False Negatives** | **9** | **0.167** |

The model had **zero false positives** (no healthy patient was flagged as cancer) but **9 false negatives** (9 cancer patients were missed). In a real screening scenario, reducing false negatives would be the top priority — potentially achieved by lowering the decision threshold at the cost of more false alarms.

---

## Visualisations

All figures are saved in `reports/figures/`:

| Figure | Description |
|--------|-------------|
| `target_distribution.png` | Class imbalance visualisation |
| `age_distribution_by_class.png` | Age distribution by cancer status |
| `symptom_prevalence.png` | Binary symptom rates by class |
| `correlation_heatmap.png` | Feature correlation matrix |
| `gender_distribution.png` | Gender × cancer cross-tabulation |
| `smoking_vs_cancer.png` | Smoking status vs diagnosis |
| `cv_model_comparison.png` | Cross-validation metric comparison |
| `confusion_matrix_final.png` | Confusion matrix (final model, test set) |
| `roc_curve_final.png` | ROC curve (AUC = 0.9537) |
| `feature_importance_final.png` | Top-15 feature importances (LR coefficients) |

---

## Feature Importance

For Logistic Regression, feature importance is derived from the absolute values of the model coefficients (after StandardScaler normalisation for AGE, OneHotEncoding for GENDER).

**Key findings:**
- `WHEEZING`, `COUGHING`, `SHORTNESS_OF_BREATH`, and `CHEST_PAIN` are among the strongest positive predictors.
- `AGE` shows a positive association — older patients appear more frequently in the cancer-positive group.
- `ANXIETY` and `PEER_PRESSURE` show weaker but non-trivial contributions, likely capturing lifestyle/behavioural patterns.

**Important limitation**: Feature importance reflects association within this specific dataset, not clinical causation. These are survey-based self-reported features; their predictive value outside this dataset is unknown.

---

## Error Analysis

**False Negatives (9 cases):** These are patients who have cancer but were predicted healthy. This is the most clinically dangerous error type. The 16.7% false-negative rate highlights the model's limitation on a small, imbalanced test set (only 8 NO and 54 YES cases in test).

**False Positives (0 cases):** Zero false positives in this test run — the model was conservative in flagging cancer absent. This may be partly due to the decision threshold (default 0.5) and the strong class imbalance.

In a real deployment, a lower decision threshold (e.g. 0.3) could improve recall at the cost of more false alarms — a trade-off that medical domain experts would need to define.

---

## Project Structure

```
lung-cancer-prediction/
│
├── data/
│   ├── raw/
│   │   └── survey_lung_cancer.csv        ← original dataset
│   └── processed/
│       └── lung_cancer_processed.csv     ← after binary remap
│
├── notebooks/
│   └── lung_cancer_analysis.ipynb        ← full EDA + modelling notebook
│
├── src/
│   ├── __init__.py
│   ├── config.py         ← paths, seeds, feature lists
│   ├── data_loader.py    ← load, validate, split
│   ├── preprocessing.py  ← ColumnTransformer, remap
│   ├── eda.py            ← all EDA figures
│   ├── train.py          ← models, CV, hyperparameter tuning
│   ├── evaluate.py       ← metrics, confusion matrix, ROC, feature importance
│   └── utils.py          ← logging, JSON, figure saving
│
├── models/
│   └── final_pipeline.joblib   ← saved final model
│
├── reports/
│   ├── figures/          ← all PNG visualisations
│   └── metrics/
│       ├── model_comparison.csv
│       └── final_model_metrics.json
│
├── tests/
│   ├── __init__.py
│   ├── test_data.py          ← dataset loading and validation tests
│   ├── test_preprocessing.py ← preprocessing pipeline tests
│   └── test_model.py         ← model training and prediction tests
│
├── main.py              ← end-to-end pipeline orchestrator
├── predict.py           ← inference demo script
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Run

### 1. Clone and install

```bash
git clone https://github.com/Ahmedali3ff/lung-cancer-prediction-ml.git
cd lung-cancer-prediction-ml
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python main.py
```

This will:
- Load and validate the dataset
- Run EDA and save figures
- Train and cross-validate all 5 models
- Run hyperparameter tuning for RF, GB, and LR
- Select and evaluate the best model on the test set
- Save all metrics, figures, and the final model

### 3. Run inference demo

```bash
python predict.py
```

Or with a custom patient record:

```bash
python predict.py '{"GENDER":"M","AGE":65,"SMOKING":1,"YELLOW_FINGERS":1,"ANXIETY":0,"PEER_PRESSURE":0,"CHRONIC_DISEASE":1,"FATIGUE":1,"ALLERGY":0,"WHEEZING":1,"ALCOHOL_CONSUMING":1,"COUGHING":1,"SHORTNESS_OF_BREATH":1,"SWALLOWING_DIFFICULTY":0,"CHEST_PAIN":1}'
```

### 4. Open the Jupyter Notebook

```bash
jupyter notebook notebooks/lung_cancer_analysis.ipynb
```

---

## Testing

```bash
pytest tests/ -v
```

Tests cover:
- Dataset loading and column integrity
- Target encoding and binary feature ranges
- Preprocessing pipeline output shapes and NaN checks
- Model training, prediction output, and probability ranges
- Model serialisation (joblib save/load)
- Reproducibility (same random_state → identical predictions)

---

## Reproducibility

- All `random_state=42` throughout (splits, models, CV, grid search)
- Binary feature remapping is deterministic (no learned parameters)
- The ColumnTransformer learns statistics only from `X_train`
- The test set is held out and evaluated exactly once

---

## Limitations

1. **Small dataset**: 309 samples is very small for a medical ML problem. Models may not generalise to different populations.
2. **Self-reported symptoms**: All features except AGE and GENDER are self-reported binary survey answers, which are prone to reporting bias and subjectivity.
3. **Class imbalance**: 87.4% positive class limits reliable evaluation of the negative class. Performance on NO-cancer patients (only 8 in the test set) is unreliable.
4. **No external validation**: The model has not been tested on any independent dataset.
5. **Binary encoding**: The dataset uses 1/2 coding without ordinal meaning — the original survey does not provide a data dictionary for all variables.
6. **Duplicate rows**: 33 duplicate rows exist in the raw data; their origin is unclear (repeat survey responses vs. data quality issues).

---

## Author

**Ahmedali3ff** — CodeAlpha Machine Learning Internship  
Task 4: Disease Prediction from Medical Data

## Results preview

<p align="center">
  <img src="reports/figures/roc_curve_final.png" alt="ROC curve of the final model" width="48%"/>
  <img src="reports/figures/confusion_matrix_final.png" alt="Confusion matrix of the final model" width="48%"/>
</p>
