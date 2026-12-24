"""Dataset loading, validation, leakage-free preprocessing, and cleaning utilities."""

from pathlib import Path
from typing import Any, BinaryIO, Union
import io

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from utils.config import (
    FEATURE_COLUMNS,
    OPTIONAL_DATE_COLUMNS,
    PCA_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
)


class DatasetValidationError(Exception):
    """Raised when an uploaded or loaded CSV dataset fails schema or integrity checks."""


def validate_dataset_columns(df: pd.DataFrame, require_target: bool = True) -> list[str]:
    """Validate required columns and return informational notices."""
    if df is None or df.empty:
        raise DatasetValidationError("The dataset is empty. Please provide a CSV file with transaction rows.")

    missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_features:
        raise DatasetValidationError(
            f"Missing required feature columns: {', '.join(missing_features)}. "
            f"Expected columns: Time, V1..V28, Amount"
            + (", Class." if require_target else ".")
        )

    if require_target and TARGET_COLUMN not in df.columns:
        raise DatasetValidationError(
            f"Missing required target column '{TARGET_COLUMN}'. "
            "Training datasets must contain Class (0 = Legitimate, 1 = Fraudulent)."
        )

    notices: list[str] = []
    detected_dates = [c for c in OPTIONAL_DATE_COLUMNS if c in df.columns]
    if detected_dates:
        notices.append(f"Optional date/timestamp column detected: {', '.join(detected_dates)}.")

    extra_cols = [
        c
        for c in df.columns
        if c not in FEATURE_COLUMNS and c != TARGET_COLUMN and c not in OPTIONAL_DATE_COLUMNS
    ]
    if extra_cols:
        notices.append(f"Additional metadata columns preserved/ignored by model: {', '.join(extra_cols[:6])}.")

    return notices


def clean_dataset(df: pd.DataFrame, require_target: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate numeric types, remove duplicates, and handle invalid target/all-null rows.

    Feature missing values are counted here and imputed strictly inside the sklearn
    preprocessing pipeline during training/inference to prevent data leakage.
    """
    notices = validate_dataset_columns(df, require_target=require_target)
    working = df.copy()
    initial_rows = len(working)

    # Coerce feature columns to numeric
    for col in FEATURE_COLUMNS:
        working[col] = pd.to_numeric(working[col], errors="coerce")

    # Ensure non-negative amounts if corrupted strings became NaN, keep NaNs for imputer unless row is unusable
    all_features_missing_mask = working[FEATURE_COLUMNS].isna().all(axis=1)
    unusable_rows_removed = int(all_features_missing_mask.sum())
    if unusable_rows_removed > 0:
        working = working.loc[~all_features_missing_mask].copy()

    invalid_target_removed = 0
    if require_target:
        working[TARGET_COLUMN] = pd.to_numeric(working[TARGET_COLUMN], errors="coerce")
        valid_target_mask = working[TARGET_COLUMN].isin([0, 1])
        invalid_target_removed = int((~valid_target_mask).sum())
        if invalid_target_removed > 0:
            working = working.loc[valid_target_mask].copy()
        working[TARGET_COLUMN] = working[TARGET_COLUMN].astype(int)

    if working.empty:
        raise DatasetValidationError("No valid transaction rows remain after schema and numeric validation.")

    # Count feature missing values (imputed later inside pipeline)
    missing_values_found = int(working[FEATURE_COLUMNS].isna().sum().sum())

    # Remove exact duplicate rows across model features (and target if training)
    dedup_subset = FEATURE_COLUMNS + ([TARGET_COLUMN] if require_target else [])
    before_dedup = len(working)
    working = working.drop_duplicates(subset=dedup_subset, keep="first").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(working))

    stats: dict[str, Any] = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(working),
        "unusable_rows_removed": unusable_rows_removed,
        "invalid_target_removed": invalid_target_removed,
        "duplicates_removed": duplicates_removed,
        "missing_values_found": missing_values_found,
        "notices": notices,
    }

    if require_target:
        fraud_count = int((working[TARGET_COLUMN] == 1).sum())
        legit_count = int((working[TARGET_COLUMN] == 0).sum())
        if fraud_count == 0 or legit_count == 0:
            raise DatasetValidationError(
                "Training dataset must contain both Legitimate (0) and Fraudulent (1) transactions."
            )
        stats["fraud_count"] = fraud_count
        stats["legit_count"] = legit_count
        stats["fraud_ratio"] = round(fraud_count / len(working), 6)

    return working, stats


def load_csv_data(
    source: Union[str, Path, BinaryIO, io.BytesIO],
    require_target: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a CSV file from disk or an uploaded file buffer and validate/clean it."""
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)
    except Exception as exc:
        raise DatasetValidationError(f"Failed to parse CSV file: {exc}") from exc

    return clean_dataset(df, require_target=require_target)


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split prior to any scaling, imputation, or resampling."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor() -> ColumnTransformer:
    """Create a leakage-safe preprocessing pipeline.

    Time and Amount are imputed with training median and scaled with RobustScaler
    (resistant to large monetary outliers). PCA features V1..V28 are median-imputed.
    """
    scale_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    pca_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("scaled_numeric", scale_pipeline, ["Time", "Amount"]),
            ("pca_features", pca_pipeline, PCA_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def generate_educational_synthetic_dataset(
    n_samples: int = 5000,
    fraud_ratio: float = 0.02,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate a synthetic dataset matching the Kaggle Credit Card Fraud schema.

    Intended strictly for unit testing or optional educational demonstration when
    the user does not yet have creditcard.csv downloaded. Not used to fabricate metrics.
    """
    rng = np.random.default_rng(random_state)
    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=14,
        n_redundant=8,
        n_clusters_per_class=2,
        weights=[1.0 - fraud_ratio, fraud_ratio],
        flip_y=0.003,
        class_sep=1.25,
        random_state=random_state,
    )

    df = pd.DataFrame(X, columns=PCA_FEATURES)
    time_vals = np.sort(rng.uniform(0, 172792, size=n_samples))
    base_amounts = rng.exponential(scale=65.0, size=n_samples)
    # Slightly higher dispersion on fraudulent transactions
    fraud_mask = y == 1
    base_amounts[fraud_mask] = rng.exponential(scale=185.0, size=int(fraud_mask.sum())) + 12.0

    df.insert(0, "Time", np.round(time_vals, 1))
    df["Amount"] = np.round(base_amounts, 2)
    df[TARGET_COLUMN] = y.astype(int)
    return df[["Time"] + PCA_FEATURES + ["Amount", TARGET_COLUMN]]
