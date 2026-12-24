"""End-to-end pytest suite covering preprocessing, training, prediction, DB, and SHAP."""

import io
import pandas as pd
import pytest

from src.data_preprocessing import (
    DatasetValidationError,
    clean_dataset,
    generate_educational_synthetic_dataset,
    load_csv_data,
)
from src.database import (
    get_dashboard_summary,
    get_latest_model_info,
    get_prediction_history,
    get_transaction_features_by_id,
    init_db,
    save_bulk_predictions,
    save_prediction_record,
)
from src.explainability import compute_global_shap, explain_single_prediction, load_shap_reference
from src.model_training import train_and_evaluate_models
from src.prediction import (
    ModelNotTrainedError,
    load_model_artifact,
    predict_bulk_transactions,
    predict_single_transaction,
)
from utils.config import FEATURE_COLUMNS, MODEL_DISPLAY_NAMES
from utils.helpers import classify_risk


def test_classify_risk_thresholds_and_low_confidence():
    pred, risk, conf, low_conf = classify_risk(0.10, low_threshold=0.30, high_threshold=0.70)
    assert pred == "Legitimate"
    assert risk == "Low Risk"
    assert low_conf is False

    pred_m, risk_m, _, low_conf_m = classify_risk(0.50, low_threshold=0.30, high_threshold=0.70)
    assert pred_m == "Suspicious"
    assert risk_m == "Medium Risk"
    assert low_conf_m is True

    pred_h, risk_h, _, low_conf_h = classify_risk(0.90, low_threshold=0.30, high_threshold=0.70)
    assert pred_h == "Potentially Fraudulent"
    assert risk_h == "High Risk"
    assert low_conf_h is False


def test_dataset_validation_rejects_invalid_csv():
    bad_csv = io.BytesIO(b"Time,Amount,V1\n10.0,50.0,0.1\n")
    with pytest.raises(DatasetValidationError):
        load_csv_data(bad_csv, require_target=True)


def test_clean_dataset_removes_duplicates_and_counts_missing():
    df = generate_educational_synthetic_dataset(n_samples=200, fraud_ratio=0.10, random_state=7)
    df_with_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df_with_dup.loc[1, "V3"] = None

    cleaned, stats = clean_dataset(df_with_dup, require_target=True)
    assert stats["duplicates_removed"] == 1
    assert stats["missing_values_found"] == 1
    assert len(cleaned) == 200


@pytest.mark.parametrize("strategy", ["class_weight", "smote"])
def test_end_to_end_training_prediction_db_and_shap(tmp_path, strategy):
    models_dir = tmp_path / "models"
    db_path = tmp_path / "test_fraud.db"
    init_db(db_path)

    # Prediction before training must raise ModelNotTrainedError
    sample_df = generate_educational_synthetic_dataset(n_samples=450, fraud_ratio=0.08, random_state=42)
    sample_tx = sample_df[FEATURE_COLUMNS].iloc[0].to_dict()
    with pytest.raises(ModelNotTrainedError):
        predict_single_transaction(sample_tx, models_dir=models_dir)

    # Train all 4 models
    metadata = train_and_evaluate_models(
        df=sample_df,
        imbalance_strategy=strategy,
        test_size=0.25,
        random_state=42,
        dataset_source="pytest_synthetic",
        models_dir=models_dir,
        db_path=db_path,
    )

    assert len(metadata["models"]) == 4
    assert metadata["best_model_key"] in MODEL_DISPLAY_NAMES
    assert (models_dir / "best_model.joblib").exists()

    model_info_df = get_latest_model_info(db_path=db_path)
    assert len(model_info_df) == 4
    assert int(model_info_df["is_best"].sum()) == 1

    # Single prediction & persistence
    single_res = predict_single_transaction(
        sample_tx,
        models_dir=models_dir,
        low_threshold=0.30,
        high_threshold=0.70,
    )
    assert 0.0 <= single_res["fraud_probability"] <= 1.0
    assert single_res["predicted_class"] in ("Legitimate", "Suspicious", "Potentially Fraudulent")

    tx_id = save_prediction_record(sample_tx, single_res, db_path=db_path)
    reconstructed = get_transaction_features_by_id(tx_id, db_path=db_path)
    assert reconstructed is not None
    assert list(reconstructed.columns) == FEATURE_COLUMNS

    # Bulk prediction with optional Timestamp column
    bulk_input = sample_df[FEATURE_COLUMNS].iloc[:25].copy()
    bulk_input["Timestamp"] = pd.date_range("2026-01-01", periods=25, freq="D").astype(str)
    bulk_res, _, used_model = predict_bulk_transactions(bulk_input, models_dir=models_dir)
    assert len(bulk_res) == 25
    assert "tx_timestamp" in bulk_res.columns

    saved_count = save_bulk_predictions(bulk_res, model_name=used_model, db_path=db_path)
    assert saved_count == 25

    summary = get_dashboard_summary(db_path=db_path)
    assert summary["total_transactions"] == 26

    history_df = get_prediction_history(limit=100, db_path=db_path)
    assert len(history_df) == 26

    # SHAP explainability across all 4 trained pipelines
    shap_ref = load_shap_reference(models_dir=models_dir)
    assert shap_ref is not None
    for model_key in MODEL_DISPLAY_NAMES:
        pipeline, _ = load_model_artifact(model_key=model_key, models_dir=models_dir)
        global_exp = compute_global_shap(
            pipeline=pipeline,
            sample_df=shap_ref["sample"].iloc[:20],
            background_df=shap_ref["background"].iloc[:20],
        )
        assert len(global_exp["importance_df"]) == len(FEATURE_COLUMNS)

        local_exp = explain_single_prediction(
            pipeline=pipeline,
            transaction_df=reconstructed,
            background_df=shap_ref["background"].iloc[:20],
        )
        assert len(local_exp["contributions_df"]) == len(FEATURE_COLUMNS)
