"""End-to-end leakage-free ML training pipeline for 4 fraud detection algorithms."""

from pathlib import Path
from typing import Any, Callable, Optional
import json

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data_preprocessing import build_preprocessor, split_train_test
from src.database import save_model_training_run
from src.evaluation import compute_classification_metrics, compute_curve_data, select_best_model
from utils.config import (
    BEST_MODEL_PATH,
    DB_PATH,
    EVAL_ARTIFACTS_PATH,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_DISPLAY_NAMES,
    MODELS_DIR,
    RANDOM_STATE,
    SHAP_REFERENCE_PATH,
)
from utils.helpers import utc_now_iso


def _build_estimator(
    model_key: str,
    imbalance_strategy: str,
    pos_weight: float,
    random_state: int,
) -> Any:
    """Instantiate one of the four supported ML classifiers."""
    use_class_weight = imbalance_strategy == "class_weight"

    if model_key == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if use_class_weight else None,
            random_state=random_state,
        )
    if model_key == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced" if use_class_weight else None,
            random_state=random_state,
        )
    if model_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample" if use_class_weight else None,
            n_jobs=-1,
            random_state=random_state,
        )
    if model_key == "xgboost":
        return XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight if use_class_weight else 1.0,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=random_state,
        )

    raise ValueError(f"Unsupported model_key: {model_key}")


def build_training_pipeline(
    model_key: str,
    imbalance_strategy: str,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
):
    """Build a leakage-free pipeline containing preprocessing, optional SMOTE, and classifier."""
    neg_count = int((y_train == 0).sum())
    pos_count = max(1, int((y_train == 1).sum()))
    pos_weight = float(neg_count / pos_count)

    preprocessor = build_preprocessor()
    estimator = _build_estimator(
        model_key=model_key,
        imbalance_strategy=imbalance_strategy,
        pos_weight=pos_weight,
        random_state=random_state,
    )

    if imbalance_strategy == "smote":
        k_neighbors = min(5, max(1, pos_count - 1))
        return ImbPipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=random_state, k_neighbors=k_neighbors)),
                ("classifier", estimator),
            ]
        )

    return SkPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def _sample_stratified(
    X: pd.DataFrame,
    y: pd.Series,
    max_rows: int,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Create a small stratified sample of rows for fast SHAP background/summary explanation."""
    if len(X) <= max_rows:
        return X.copy()
    fraud_idx = y[y == 1].index
    legit_idx = y[y == 0].index
    n_fraud = min(len(fraud_idx), max(10, int(max_rows * 0.25)))
    n_legit = min(len(legit_idx), max_rows - n_fraud)

    rng = np.random.default_rng(random_state)
    chosen_fraud = rng.choice(fraud_idx.to_numpy(), size=n_fraud, replace=False) if len(fraud_idx) > 0 else np.array([], dtype=int)
    chosen_legit = rng.choice(legit_idx.to_numpy(), size=n_legit, replace=False) if len(legit_idx) > 0 else np.array([], dtype=int)
    chosen = np.concatenate([chosen_fraud, chosen_legit])
    return X.loc[chosen].reset_index(drop=True)


def train_and_evaluate_models(
    df: pd.DataFrame,
    imbalance_strategy: str = "class_weight",
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    dataset_source: str = "Uploaded / Local CSV",
    models_dir: Path = MODELS_DIR,
    db_path: Path = DB_PATH,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> dict[str, Any]:
    """Train all 4 ML models on stratified train split, evaluate on test split, and persist artifacts."""
    if imbalance_strategy not in ("class_weight", "smote"):
        raise ValueError("imbalance_strategy must be 'class_weight' or 'smote'.")

    models_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_train_test(
        df=df,
        test_size=test_size,
        random_state=random_state,
    )

    model_keys = list(MODEL_DISPLAY_NAMES.keys())
    results: list[dict[str, Any]] = []
    eval_artifacts: dict[str, Any] = {}
    trained_pipelines: dict[str, Any] = {}

    for idx, model_key in enumerate(model_keys, start=1):
        display_name = MODEL_DISPLAY_NAMES[model_key]
        if progress_callback is not None:
            progress_callback(display_name, idx, len(model_keys))

        pipeline = build_training_pipeline(
            model_key=model_key,
            imbalance_strategy=imbalance_strategy,
            y_train=y_train,
            random_state=random_state,
        )
        pipeline.fit(X_train, y_train)

        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        metrics = compute_classification_metrics(y_test.to_numpy(), y_pred, y_prob)
        curves = compute_curve_data(y_test.to_numpy(), y_prob)

        artifact_path = models_dir / f"{model_key}.joblib"
        joblib.dump(pipeline, artifact_path)
        trained_pipelines[model_key] = pipeline

        model_record = {
            "model_key": model_key,
            "model_name": display_name,
            "is_best": False,
            "artifact_path": str(artifact_path),
            **metrics,
        }
        results.append(model_record)

        eval_artifacts[model_key] = {
            "model_key": model_key,
            "model_name": display_name,
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "confusion_matrix": metrics["confusion_matrix"],
            "curves": curves,
        }

    best_model_info = select_best_model(results)
    best_key = best_model_info["model_key"]
    best_pipeline = trained_pipelines[best_key]

    best_path = models_dir / BEST_MODEL_PATH.name
    joblib.dump(best_pipeline, best_path)

    # Save SHAP background & explanation reference sample (no full dataset required at inference time)
    shap_ref = {
        "background": _sample_stratified(X_train[FEATURE_COLUMNS], y_train, max_rows=100, random_state=random_state),
        "sample": _sample_stratified(X_test[FEATURE_COLUMNS], y_test, max_rows=200, random_state=random_state),
    }
    joblib.dump(shap_ref, models_dir / SHAP_REFERENCE_PATH.name)
    joblib.dump(eval_artifacts, models_dir / EVAL_ARTIFACTS_PATH.name)

    trained_at = utc_now_iso()
    metadata = {
        "trained_at": trained_at,
        "dataset_source": dataset_source,
        "imbalance_strategy": imbalance_strategy,
        "test_size": test_size,
        "random_state": random_state,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_fraud_count": int((y_train == 1).sum()),
        "test_fraud_count": int((y_test == 1).sum()),
        "best_model_key": best_key,
        "best_model_name": best_model_info["model_name"],
        "best_selection_score": best_model_info["selection_score"],
        "models": results,
    }

    metadata_file = models_dir / METADATA_PATH.name
    metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    save_model_training_run(results=results, metadata=metadata, db_path=db_path)

    return metadata
