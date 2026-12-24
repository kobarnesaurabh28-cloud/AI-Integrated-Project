"""Single-transaction and bulk CSV fraud prediction engine."""

from pathlib import Path
from typing import Any, Optional
import json

import joblib
import pandas as pd

from src.data_preprocessing import clean_dataset
from utils.config import (
    BEST_MODEL_PATH,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_DISPLAY_NAMES,
    MODELS_DIR,
)
from utils.helpers import (
    classify_risk,
    extract_optional_timestamp,
    generate_transaction_id,
    utc_now_iso,
)


class ModelNotTrainedError(FileNotFoundError):
    """Raised when prediction is attempted before a trained model artifact exists."""


def load_training_metadata(models_dir: Path = MODELS_DIR) -> Optional[dict[str, Any]]:
    """Read persisted training metadata JSON if available."""
    meta_file = models_dir / METADATA_PATH.name
    if not meta_file.exists():
        return None
    try:
        return json.loads(meta_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def resolve_model_path(model_key: Optional[str] = None, models_dir: Path = MODELS_DIR) -> tuple[Path, str]:
    """Resolve model artifact path and human-readable model name."""
    if model_key and model_key != "best":
        candidate = models_dir / f"{model_key}.joblib"
        if not candidate.exists():
            raise ModelNotTrainedError(
                f"Model artifact '{candidate.name}' was not found. Please train models first."
            )
        return candidate, MODEL_DISPLAY_NAMES.get(model_key, model_key)

    best_path = models_dir / BEST_MODEL_PATH.name
    if not best_path.exists():
        raise ModelNotTrainedError(
            "No trained fraud detection model found. Please train models on the Model Performance page first."
        )

    metadata = load_training_metadata(models_dir)
    best_name = metadata.get("best_model_name", "Best Trained Model") if metadata else "Best Trained Model"
    return best_path, best_name


def load_model_artifact(model_key: Optional[str] = None, models_dir: Path = MODELS_DIR) -> tuple[Any, str]:
    """Load a trained scikit-learn/imblearn pipeline from disk."""
    model_path, model_name = resolve_model_path(model_key=model_key, models_dir=models_dir)
    pipeline = joblib.load(model_path)
    return pipeline, model_name


def predict_single_transaction(
    transaction_data: dict[str, Any],
    model_key: Optional[str] = None,
    models_dir: Path = MODELS_DIR,
    low_threshold: float = DEFAULT_LOW_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
) -> dict[str, Any]:
    """Score a single transaction dictionary and return prediction, probability, risk level, and flags."""
    missing = [col for col in FEATURE_COLUMNS if col not in transaction_data]
    if missing:
        raise ValueError(f"Missing required transaction features: {', '.join(missing)}")

    row_values: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        try:
            row_values[col] = float(transaction_data[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for '{col}': {transaction_data[col]}") from exc

    input_df = pd.DataFrame([row_values])[FEATURE_COLUMNS]
    pipeline, model_name = load_model_artifact(model_key=model_key, models_dir=models_dir)

    fraud_probability = float(pipeline.predict_proba(input_df)[:, 1][0])
    predicted_class, risk_level, confidence_score, is_low_confidence = classify_risk(
        fraud_probability,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )

    tx_id = str(transaction_data.get("transaction_id") or generate_transaction_id("TXN"))
    return {
        "transaction_id": tx_id,
        "model_name": model_name,
        "fraud_probability": round(fraud_probability, 6),
        "predicted_class": predicted_class,
        "risk_level": risk_level,
        "confidence_score": confidence_score,
        "is_low_confidence": is_low_confidence,
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "prediction_timestamp": utc_now_iso(),
        "input_df": input_df,
    }


def predict_bulk_transactions(
    df: pd.DataFrame,
    model_key: Optional[str] = None,
    models_dir: Path = MODELS_DIR,
    low_threshold: float = DEFAULT_LOW_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Validate and score a DataFrame of multiple transactions."""
    cleaned_df, clean_stats = clean_dataset(df, require_target=False)
    pipeline, model_name = load_model_artifact(model_key=model_key, models_dir=models_dir)

    X = cleaned_df[FEATURE_COLUMNS]
    probabilities = pipeline.predict_proba(X)[:, 1]

    result_df = cleaned_df.copy()

    # Preserve Transaction_ID if provided, otherwise generate anonymized IDs
    if "Transaction_ID" in result_df.columns:
        result_df["Transaction_ID"] = result_df["Transaction_ID"].astype(str)
    else:
        result_df.insert(
            0,
            "Transaction_ID",
            [generate_transaction_id("BULK") for _ in range(len(result_df))],
        )

    parsed_ts = extract_optional_timestamp(result_df)
    if parsed_ts is not None:
        result_df["tx_timestamp"] = parsed_ts.dt.strftime("%Y-%m-%d %H:%M:%S")

    predicted_classes: list[str] = []
    risk_levels: list[str] = []
    confidence_scores: list[float] = []
    low_conf_flags: list[bool] = []

    for prob in probabilities:
        pred_cls, risk_lvl, conf, low_conf = classify_risk(
            float(prob),
            low_threshold=low_threshold,
            high_threshold=high_threshold,
        )
        predicted_classes.append(pred_cls)
        risk_levels.append(risk_lvl)
        confidence_scores.append(conf)
        low_conf_flags.append(low_conf)

    result_df["Fraud_Probability"] = [round(float(p), 6) for p in probabilities]
    result_df["Predicted_Class"] = predicted_classes
    result_df["Risk_Level"] = risk_levels
    result_df["Confidence_Score"] = confidence_scores
    result_df["Low_Confidence_Flag"] = low_conf_flags

    return result_df, clean_stats, model_name
