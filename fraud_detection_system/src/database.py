"""SQLite persistence layer for transactions, prediction history, and model metadata."""

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional
import json
import sqlite3

import pandas as pd

from utils.config import DB_PATH, FEATURE_COLUMNS, PCA_FEATURES
from utils.helpers import generate_transaction_id, utc_now_iso


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a safely managed SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create required database tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                tx_timestamp TEXT,
                time_elapsed REAL NOT NULL,
                amount REAL NOT NULL,
                features_json TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                is_low_confidence INTEGER NOT NULL,
                prediction_timestamp TEXT NOT NULL,
                FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_info (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_key TEXT NOT NULL,
                model_name TEXT NOT NULL,
                is_best INTEGER NOT NULL,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                f1_score REAL NOT NULL,
                roc_auc REAL NOT NULL,
                pr_auc REAL NOT NULL,
                selection_score REAL NOT NULL,
                imbalance_strategy TEXT NOT NULL,
                train_samples INTEGER NOT NULL,
                test_samples INTEGER NOT NULL,
                trained_at TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                metrics_json TEXT NOT NULL
            );
            """
        )


def _extract_pca_json(row_dict: dict[str, Any]) -> str:
    """Serialize only anonymized PCA features V1..V28 without storing sensitive card PII."""
    pca_payload = {col: float(row_dict.get(col, 0.0)) for col in PCA_FEATURES}
    return json.dumps(pca_payload)


def save_prediction_record(
    transaction_data: dict[str, Any],
    prediction_result: dict[str, Any],
    source: str = "single_prediction",
    tx_timestamp: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> str:
    """Persist a single transaction and its ML prediction to SQLite."""
    init_db(db_path)
    tx_id = str(transaction_data.get("transaction_id") or prediction_result.get("transaction_id") or generate_transaction_id())
    now_iso = utc_now_iso()
    pred_ts = str(prediction_result.get("prediction_timestamp") or now_iso)
    features_json = _extract_pca_json(transaction_data)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO transactions (
                transaction_id, tx_timestamp, time_elapsed, amount, features_json, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                tx_id,
                tx_timestamp,
                float(transaction_data["Time"]),
                float(transaction_data["Amount"]),
                features_json,
                source,
                now_iso,
            ),
        )
        conn.execute(
            """
            INSERT INTO prediction_history (
                transaction_id, model_name, predicted_class, fraud_probability,
                risk_level, confidence_score, is_low_confidence, prediction_timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                tx_id,
                str(prediction_result["model_name"]),
                str(prediction_result["predicted_class"]),
                float(prediction_result["fraud_probability"]),
                str(prediction_result["risk_level"]),
                float(prediction_result["confidence_score"]),
                int(bool(prediction_result["is_low_confidence"])),
                pred_ts,
            ),
        )
    return tx_id


def save_bulk_predictions(
    results_df: pd.DataFrame,
    model_name: str,
    source: str = "bulk_csv",
    db_path: Path = DB_PATH,
) -> int:
    """Persist a batch of scored transactions efficiently inside a single SQLite transaction."""
    if results_df.empty:
        return 0

    init_db(db_path)
    now_iso = utc_now_iso()
    tx_rows = []
    pred_rows = []

    has_tx_ts = "tx_timestamp" in results_df.columns

    for row in results_df.to_dict(orient="records"):
        tx_id = str(row.get("Transaction_ID") or generate_transaction_id("BULK"))
        tx_ts = row.get("tx_timestamp") if has_tx_ts and pd.notna(row.get("tx_timestamp")) else None
        if tx_ts is not None:
            tx_ts = str(tx_ts)

        tx_rows.append(
            (
                tx_id,
                tx_ts,
                float(row["Time"]),
                float(row["Amount"]),
                _extract_pca_json(row),
                source,
                now_iso,
            )
        )
        pred_rows.append(
            (
                tx_id,
                model_name,
                str(row["Predicted_Class"]),
                float(row["Fraud_Probability"]),
                str(row["Risk_Level"]),
                float(row["Confidence_Score"]),
                int(bool(row["Low_Confidence_Flag"])),
                now_iso,
            )
        )

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO transactions (
                transaction_id, tx_timestamp, time_elapsed, amount, features_json, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            tx_rows,
        )
        conn.executemany(
            """
            INSERT INTO prediction_history (
                transaction_id, model_name, predicted_class, fraud_probability,
                risk_level, confidence_score, is_low_confidence, prediction_timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            pred_rows,
        )

    return len(pred_rows)


def get_prediction_history(
    limit: int = 1000,
    predicted_class: Optional[str] = None,
    risk_level: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Fetch joined transaction and prediction history records with optional filtering."""
    init_db(db_path)
    query = """
        SELECT
            ph.id AS record_id,
            ph.transaction_id,
            t.tx_timestamp,
            t.time_elapsed AS Time,
            t.amount AS Amount,
            ph.model_name,
            ph.predicted_class,
            ph.fraud_probability,
            ph.risk_level,
            ph.confidence_score,
            ph.is_low_confidence,
            t.source,
            ph.prediction_timestamp
        FROM prediction_history ph
        INNER JOIN transactions t ON ph.transaction_id = t.transaction_id
        WHERE 1=1
    """
    params: list[Any] = []
    if predicted_class and predicted_class != "All":
        query += " AND ph.predicted_class = ?"
        params.append(predicted_class)
    if risk_level and risk_level != "All":
        query += " AND ph.risk_level = ?"
        params.append(risk_level)

    query += " ORDER BY ph.id DESC LIMIT ?;"
    params.append(int(limit))

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def get_transaction_features_by_id(transaction_id: str, db_path: Path = DB_PATH) -> Optional[pd.DataFrame]:
    """Reconstruct a single-row model input DataFrame for an analyzed transaction ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT time_elapsed, amount, features_json FROM transactions WHERE transaction_id = ?;",
            (transaction_id,),
        ).fetchone()

    if row is None:
        return None

    pca_dict = json.loads(row["features_json"])
    record: dict[str, float] = {"Time": float(row["time_elapsed"]), "Amount": float(row["amount"])}
    for col in PCA_FEATURES:
        record[col] = float(pca_dict.get(col, 0.0))

    return pd.DataFrame([record])[FEATURE_COLUMNS]


def get_dashboard_summary(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Aggregate real dashboard metrics directly from SQLite prediction history."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_transactions,
                SUM(CASE WHEN ph.predicted_class = 'Legitimate' THEN 1 ELSE 0 END) AS legitimate_count,
                SUM(CASE WHEN ph.predicted_class = 'Suspicious' THEN 1 ELSE 0 END) AS suspicious_count,
                SUM(CASE WHEN ph.predicted_class = 'Potentially Fraudulent' THEN 1 ELSE 0 END) AS fraudulent_count,
                SUM(CASE WHEN ph.risk_level = 'High Risk' THEN 1 ELSE 0 END) AS high_risk_count,
                COALESCE(SUM(t.amount), 0.0) AS total_amount,
                COALESCE(AVG(ph.fraud_probability), 0.0) AS avg_probability
            FROM prediction_history ph
            INNER JOIN transactions t ON ph.transaction_id = t.transaction_id;
            """
        ).fetchone()

    total = int(row["total_transactions"] or 0)
    legit = int(row["legitimate_count"] or 0)
    suspicious = int(row["suspicious_count"] or 0)
    fraud = int(row["fraudulent_count"] or 0)
    high_risk = int(row["high_risk_count"] or 0)
    flagged = suspicious + fraud
    detection_rate = (fraud / total) if total > 0 else 0.0
    flagged_rate = (flagged / total) if total > 0 else 0.0

    return {
        "total_transactions": total,
        "legitimate_count": legit,
        "suspicious_count": suspicious,
        "fraudulent_count": fraud,
        "high_risk_count": high_risk,
        "fraud_detection_rate": detection_rate,
        "flagged_rate": flagged_rate,
        "total_amount": float(row["total_amount"] or 0.0),
        "avg_probability": float(row["avg_probability"] or 0.0),
    }


def save_model_training_run(results: list[dict[str, Any]], metadata: dict[str, Any], db_path: Path = DB_PATH) -> None:
    """Record a completed model training run into SQLite model_info."""
    init_db(db_path)
    trained_at = str(metadata.get("trained_at") or utc_now_iso())
    imbalance_strategy = str(metadata.get("imbalance_strategy", "class_weight"))
    train_samples = int(metadata.get("train_samples", 0))
    test_samples = int(metadata.get("test_samples", 0))

    with get_connection(db_path) as conn:
        # Clear previous best flag so latest run reflects current active artifacts
        conn.execute("DELETE FROM model_info;")
        for item in results:
            conn.execute(
                """
                INSERT INTO model_info (
                    model_key, model_name, is_best, accuracy, precision_score, recall_score,
                    f1_score, roc_auc, pr_auc, selection_score, imbalance_strategy,
                    train_samples, test_samples, trained_at, artifact_path, metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(item["model_key"]),
                    str(item["model_name"]),
                    int(bool(item.get("is_best", False))),
                    float(item["accuracy"]),
                    float(item["precision"]),
                    float(item["recall"]),
                    float(item["f1_score"]),
                    float(item["roc_auc"]),
                    float(item["pr_auc"]),
                    float(item["selection_score"]),
                    imbalance_strategy,
                    train_samples,
                    test_samples,
                    trained_at,
                    str(item["artifact_path"]),
                    json.dumps(item),
                ),
            )


def get_latest_model_info(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Retrieve stored model training benchmark records from SQLite."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM model_info ORDER BY is_best DESC, selection_score DESC;",
            conn,
        )


def clear_prediction_history(db_path: Path = DB_PATH) -> None:
    """Delete stored prediction history and transaction records."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM prediction_history;")
        conn.execute("DELETE FROM transactions;")
