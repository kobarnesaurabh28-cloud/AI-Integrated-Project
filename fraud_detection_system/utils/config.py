"""Central configuration constants for the AI-Powered Intelligent Fraud Detection System."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
ASSETS_DIR: Path = BASE_DIR / "assets"

DB_PATH: Path = DATA_DIR / "fraud_detection.db"
DEFAULT_DATASET_PATH: Path = DATA_DIR / "creditcard.csv"
METADATA_PATH: Path = MODELS_DIR / "training_metadata.json"
EVAL_ARTIFACTS_PATH: Path = MODELS_DIR / "evaluation_artifacts.joblib"
SHAP_REFERENCE_PATH: Path = MODELS_DIR / "shap_reference.joblib"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
CSS_PATH: Path = ASSETS_DIR / "style.css"

PCA_FEATURES: list[str] = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS: list[str] = ["Time"] + PCA_FEATURES + ["Amount"]
TRANSFORMED_FEATURE_COLUMNS: list[str] = ["Time", "Amount"] + PCA_FEATURES
TARGET_COLUMN: str = "Class"

OPTIONAL_DATE_COLUMNS: list[str] = [
    "Date",
    "Timestamp",
    "TransactionDate",
    "tx_timestamp",
    "date",
    "timestamp",
]

# Configurable risk probability thresholds
# Low Risk: prob < low_max -> Legitimate
# Medium Risk: low_max <= prob < high_min -> Suspicious
# High Risk: prob >= high_min -> Potentially Fraudulent
DEFAULT_LOW_THRESHOLD: float = 0.30
DEFAULT_HIGH_THRESHOLD: float = 0.70

# Confidence threshold below which a low-confidence warning is raised
LOW_CONFIDENCE_THRESHOLD: float = 0.35

# Composite score weights for selecting the best fraud detection model
# Prioritizes Precision-Recall AUC and Fraud Recall over raw Accuracy
MODEL_SELECTION_WEIGHTS: dict[str, float] = {
    "pr_auc": 0.45,
    "recall": 0.35,
    "f1_score": 0.20,
}

RANDOM_STATE: int = 42

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

PREDICTION_LABELS: tuple[str, ...] = (
    "Legitimate",
    "Suspicious",
    "Potentially Fraudulent",
)

RISK_LEVELS: tuple[str, ...] = (
    "Low Risk",
    "Medium Risk",
    "High Risk",
)

KAGGLE_DATASET_URL: str = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
