# AI-Powered Intelligent Fraud Detection System

An end-to-end financial machine learning platform for analyzing payment transactions, training and benchmarking fraud classification models without data leakage, scoring single or bulk CSV transactions, persisting audit records in SQLite, and explaining model predictions with SHAP.

> **Disclaimer:** This is an educational and portfolio-level fraud detection prototype, not a certified production banking security system.

---

## 1. Problem Statement & Objectives

Credit card fraud datasets are severely imbalanced (fraud often represents < 0.2% of transactions), causing naive classifiers and accuracy-only metrics to fail silently. This project solves that problem by:

- Validating and cleaning transaction data (`Time`, `V1`–`V28`, `Amount`, `Class`) while preventing data leakage across train/test splits.
- Training and benchmarking four supervised ML algorithms using **class weighting** or **SMOTE oversampling inside the training pipeline only**.
- Selecting the best model using a fraud-focused composite metric prioritizing **PR-AUC**, **Recall**, and **F1 Score** rather than raw accuracy.
- Classifying transactions into **Legitimate (Low Risk)**, **Suspicious (Medium Risk)**, and **Potentially Fraudulent (High Risk)** using configurable risk thresholds.
- Providing **Explainable AI (SHAP)** attributions at both global and individual transaction levels.

---

## 2. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & UI** | Streamlit, Custom Fintech Dark-Navy CSS, Plotly |
| **Machine Learning** | Scikit-learn, XGBoost, Imbalanced-learn (SMOTE) |
| **Explainability** | SHAP (`TreeExplainer`, `LinearExplainer`), Matplotlib |
| **Data Processing** | Pandas, NumPy, Joblib |
| **Database** | SQLite (`transactions`, `prediction_history`, `model_info`) |
| **Testing** | Pytest |

---

## 3. Core Features

1. **Overview Dashboard:** Live KPI cards and Plotly visualizations sourced strictly from SQLite prediction history and trained model benchmarks (conditional Monthly Trends rendered only when valid calendar timestamps exist).
2. **Real-Time Fraud Prediction:** Interactive transaction input form (plus optional CSV row loader), configurable risk thresholds, low-confidence warnings, and per-transaction SHAP explanations.
3. **Bulk Transaction Analysis:** CSV upload, schema validation, batch scoring, risk highlighting, prediction/risk filtering, SQLite persistence, and CSV export.
4. **Transaction History:** Searchable, filterable SQLite audit log storing anonymized transaction IDs and PCA vectors without sensitive card numbers/PII.
5. **Model Performance Console:** Leakage-free training pipeline for Logistic Regression, Decision Tree, Random Forest, and XGBoost with Confusion Matrices, ROC Curves, Precision-Recall Curves, and comparison charts.
6. **Explainable AI (SHAP):** Global feature importance, SHAP summary beeswarm plot, and single-transaction positive/negative risk driver breakdowns with correlation-vs-causation disclaimers.
7. **Settings & Privacy Controls:** Configurable Low/High risk probability thresholds and SQLite history management.

---

## 4. System Architecture

```text
fraud_detection_system/
├── app.py                     # Streamlit entry point & sidebar navigation
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml       # Dark navy theme & upload config
├── assets/style.css             # Custom fintech CSS
├── data/                        # Place creditcard.csv here; SQLite DB stored here
├── models/                      # Persisted .joblib pipelines, eval curves, metadata
├── src/
│   ├── data_preprocessing.py    # CSV validation, deduplication, ColumnTransformer
│   ├── model_training.py        # Stratified split, ImbPipeline/SkPipeline training
│   ├── evaluation.py            # PR-AUC, ROC-AUC, Recall, Precision, F1, Plotly charts
│   ├── prediction.py            # Single & bulk transaction inference
│   ├── explainability.py        # Global & local SHAP explanations
│   └── database.py              # SQLite schema & parameterized CRUD operations
├── pages/
│   ├── dashboard.py
│   ├── prediction.py
│   ├── bulk_analysis.py
│   ├── history.py
│   ├── model_performance.py
│   ├── explainable_ai.py
│   └── settings_about.py
├── utils/
│   ├── config.py
│   └── helpers.py
└── tests/
    └── test_prediction.py
```

---

## 5. Dataset Information

This platform is designed for the **Kaggle Credit Card Fraud Detection** dataset:
- URL: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Features: `Time` (seconds elapsed), `V1`–`V28` (anonymized PCA components), `Amount`, and `Class` (`0 = Legitimate`, `1 = Fraudulent`).
- Download `creditcard.csv` from Kaggle and place it in `data/creditcard.csv`, or upload it directly inside the **Model Performance** page.
- No fake performance metrics or pre-populated dummy transactions are ever generated.

---

## 6. ML Algorithms & Evaluation Strategy

1. **Logistic Regression** (`class_weight="balanced"` or SMOTE)
2. **Decision Tree** (`max_depth=10`, `class_weight="balanced"` or SMOTE)
3. **Random Forest** (`n_estimators=120`, `class_weight="balanced_subsample"` or SMOTE)
4. **XGBoost** (`scale_pos_weight` or SMOTE)

**Model Selection Formula:**
$$\text{Selection Score} = 0.45 \times \text{PR-AUC} + 0.35 \times \text{Recall} + 0.20 \times \text{F1 Score}$$

---

## 7. Installation & Execution Instructions (Windows PowerShell)


# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run automated unit & integration tests
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

---

## 8. Screenshots Section

*(Add screenshots of Overview Dashboard, Fraud Prediction with SHAP, Bulk Analysis, and Model Performance curves after running locally.)*

---

## 9. Future Enhancements

- Hyperparameter tuning via stratified `RandomizedSearchCV` optimizing PR-AUC.
- FastAPI inference microservice + Docker containerization.
- Drift monitoring on incoming transaction distributions (`Amount` and `V1`–`V28` PSI).
