"""Explainable AI (SHAP) module for global and per-transaction interpretability."""

from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap

from utils.config import FEATURE_COLUMNS, MODELS_DIR, SHAP_REFERENCE_PATH, TRANSFORMED_FEATURE_COLUMNS


def load_shap_reference(models_dir: Path = MODELS_DIR) -> Optional[dict[str, pd.DataFrame]]:
    """Load saved stratified background and evaluation sample DataFrames for SHAP."""
    ref_file = models_dir / SHAP_REFERENCE_PATH.name
    if not ref_file.exists():
        return None
    try:
        return joblib.load(ref_file)
    except Exception:
        return None


def _transform_features(pipeline: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Apply the fitted preprocessing step and label columns consistently."""
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(X[FEATURE_COLUMNS])
    return pd.DataFrame(transformed, columns=TRANSFORMED_FEATURE_COLUMNS)


def _extract_positive_shap_values(shap_raw: Any, expected_raw: Any) -> tuple[np.ndarray, float]:
    """Normalize SHAP output across binary TreeExplainer/LinearExplainer variants to class=1."""
    if isinstance(shap_raw, list):
        values = np.asarray(shap_raw[1] if len(shap_raw) > 1 else shap_raw[0], dtype=float)
    else:
        arr = np.asarray(shap_raw, dtype=float)
        if arr.ndim == 3:
            # Shape: (n_samples, n_features, n_classes)
            values = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        else:
            values = arr

    if isinstance(expected_raw, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_raw, dtype=float).ravel()
        base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base_val = float(expected_raw)

    return values, base_val


def _build_explainer(pipeline: Any, background_trans: pd.DataFrame):
    """Instantiate the appropriate SHAP explainer for the pipeline's classifier."""
    classifier = pipeline.named_steps["classifier"]
    cls_name = classifier.__class__.__name__.lower()

    if "logistic" in cls_name:
        return shap.LinearExplainer(classifier, background_trans)
    return shap.TreeExplainer(classifier)


def compute_global_shap(
    pipeline: Any,
    sample_df: pd.DataFrame,
    background_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Compute global SHAP feature importance and transformed sample matrix."""
    X_trans = _transform_features(pipeline, sample_df)
    bg_trans = _transform_features(pipeline, background_df) if background_df is not None else X_trans.iloc[: min(50, len(X_trans))]

    explainer = _build_explainer(pipeline, bg_trans)
    shap_raw = explainer.shap_values(X_trans)
    shap_vals, base_val = _extract_positive_shap_values(shap_raw, explainer.expected_value)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)

    importance_df = (
        pd.DataFrame(
            {
                "Feature": TRANSFORMED_FEATURE_COLUMNS,
                "Mean_Abs_SHAP": mean_abs,
                "Mean_Signed_SHAP": mean_signed,
            }
        )
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "importance_df": importance_df,
        "shap_values": shap_vals,
        "X_transformed": X_trans,
        "base_value": base_val,
    }


def explain_single_prediction(
    pipeline: Any,
    transaction_df: pd.DataFrame,
    background_df: Optional[pd.DataFrame] = None,
    top_n: int = 12,
) -> dict[str, Any]:
    """Compute per-feature SHAP contributions for a single transaction."""
    X_trans = _transform_features(pipeline, transaction_df.iloc[[0]])
    bg_trans = _transform_features(pipeline, background_df) if background_df is not None else X_trans

    explainer = _build_explainer(pipeline, bg_trans)
    shap_raw = explainer.shap_values(X_trans)
    shap_vals, base_val = _extract_positive_shap_values(shap_raw, explainer.expected_value)

    row_shap = shap_vals[0]
    raw_row = transaction_df[FEATURE_COLUMNS].iloc[0]

    contrib_df = pd.DataFrame(
        {
            "Feature": TRANSFORMED_FEATURE_COLUMNS,
            "Raw_Value": [float(raw_row[col]) for col in TRANSFORMED_FEATURE_COLUMNS],
            "SHAP_Contribution": [float(v) for v in row_shap],
            "Abs_SHAP": [abs(float(v)) for v in row_shap],
        }
    ).sort_values("Abs_SHAP", ascending=False).reset_index(drop=True)

    return {
        "base_value": base_val,
        "contributions_df": contrib_df,
        "top_contributions_df": contrib_df.head(top_n).copy(),
        "top_risk_drivers": contrib_df[contrib_df["SHAP_Contribution"] > 0].head(5),
        "top_safe_drivers": contrib_df[contrib_df["SHAP_Contribution"] < 0].head(5),
    }


def plot_global_importance_plotly(importance_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Create a horizontal Plotly bar chart of global mean |SHAP| feature importance."""
    top_df = importance_df.head(top_n).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top_df["Mean_Abs_SHAP"],
            y=top_df["Feature"],
            orientation="h",
            marker=dict(
                color=top_df["Mean_Abs_SHAP"],
                colorscale=[[0, "#0284C7"], [1, "#38BDF8"]],
            ),
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.5f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=f"Top {top_n} Globally Important Features (Mean |SHAP|)", font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 27, 46, 0.65)",
        font=dict(color="#CBD5E1"),
        height=440,
        margin=dict(l=60, r=25, t=50, b=40),
        xaxis_title="Mean |SHAP Value| (Impact on Model Output)",
        yaxis_title="",
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    return fig


def plot_local_contributions_plotly(top_contrib_df: pd.DataFrame, title: str = "Transaction Feature Contributions (SHAP)") -> go.Figure:
    """Plot positive (risk-increasing) and negative (risk-decreasing) feature SHAP contributions."""
    ordered = top_contrib_df.iloc[::-1]
    colors = ["#EF4444" if val > 0 else "#10B981" for val in ordered["SHAP_Contribution"]]
    labels = [f"{feat} ({val:.2f})" for feat, val in zip(ordered["Feature"], ordered["Raw_Value"])]

    fig = go.Figure(
        go.Bar(
            x=ordered["SHAP_Contribution"],
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>SHAP Impact: %{x:+.5f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_dash="dash", line_color="#94A3B8")
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 27, 46, 0.65)",
        font=dict(color="#CBD5E1"),
        height=420,
        margin=dict(l=90, r=25, t=50, b=40),
        xaxis_title="SHAP Value (Red = Higher Fraud Risk, Green = Lower Fraud Risk)",
        yaxis_title="",
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    return fig


def render_shap_summary_matplotlib(shap_values: np.ndarray, X_transformed: pd.DataFrame, max_display: int = 15):
    """Render a dark-themed Matplotlib SHAP beeswarm summary figure."""
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="#0F172A")
    shap.summary_plot(
        shap_values,
        X_transformed,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    fig = plt.gcf()
    fig.patch.set_facecolor("#0F172A")
    for axis in fig.axes:
        axis.set_facecolor("#111B2E")
        axis.tick_params(colors="#CBD5E1")
        axis.xaxis.label.set_color("#CBD5E1")
        axis.yaxis.label.set_color("#CBD5E1")
    plt.tight_layout()
    return fig
