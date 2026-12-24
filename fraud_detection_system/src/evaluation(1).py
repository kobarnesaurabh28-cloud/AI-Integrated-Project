"""Model evaluation metrics, fraud-focused model selection, and interactive charts."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils.config import MODEL_SELECTION_WEIGHTS


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute fraud-relevant classification metrics on a held-out evaluation set."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_pred_arr = np.asarray(y_pred).astype(int)
    y_prob_arr = np.asarray(y_prob).astype(float)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    unique_classes = np.unique(y_true_arr)
    if len(unique_classes) > 1:
        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])

    # Composite score prioritizing PR-AUC and Recall over raw Accuracy
    selection_score = (
        MODEL_SELECTION_WEIGHTS["pr_auc"] * pr_auc
        + MODEL_SELECTION_WEIGHTS["recall"] * rec
        + MODEL_SELECTION_WEIGHTS["f1_score"] * f1
    )

    return {
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "selection_score": round(float(selection_score), 6),
        "confusion_matrix": cm.tolist(),
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 350) -> tuple[list[float], list[float]]:
    """Downsample dense curve arrays while preserving endpoints."""
    if len(x) <= max_points:
        return [float(v) for v in x], [float(v) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [float(x[i]) for i in idx], [float(y[i]) for i in idx]


def compute_curve_data(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, list[float]]:
    """Compute ROC and Precision-Recall curve points for visualization."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob).astype(float)

    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    precision_vals, recall_vals, _ = precision_recall_curve(y_true_arr, y_prob_arr)

    fpr_ds, tpr_ds = _downsample_curve(fpr, tpr)
    rec_ds, prec_ds = _downsample_curve(recall_vals[::-1], precision_vals[::-1])

    return {
        "fpr": fpr_ds,
        "tpr": tpr_ds,
        "recall_curve": rec_ds,
        "precision_curve": prec_ds,
    }


def select_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest-scoring model based on fraud detection PR-AUC, Recall, and F1."""
    if not results:
        raise ValueError("Cannot select best model from empty results list.")
    ranked = sorted(
        results,
        key=lambda item: (item["selection_score"], item["pr_auc"], item["recall"]),
        reverse=True,
    )
    best_key = ranked[0]["model_key"]
    for item in results:
        item["is_best"] = item["model_key"] == best_key
    return ranked[0]


def _apply_fintech_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent dark-navy fintech styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 27, 46, 0.65)",
        font=dict(color="#CBD5E1", family="Inter, sans-serif"),
        height=height,
        margin=dict(l=45, r=25, t=52, b=45),
        legend=dict(
            bgcolor="rgba(10, 17, 32, 0.7)",
            bordercolor="rgba(148, 163, 184, 0.2)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)")
    return fig


def plot_confusion_matrix(cm: list[list[int]], model_name: str) -> go.Figure:
    """Build an annotated confusion matrix heatmap."""
    z = np.array(cm)
    labels = ["Legitimate (0)", "Fraudulent (1)"]
    text = [
        [f"TN: {z[0, 0]:,}", f"FP: {z[0, 1]:,}"],
        [f"FN: {z[1, 0]:,}", f"TP: {z[1, 1]:,}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=13, color="#FFFFFF"),
            colorscale=[[0.0, "#111B2E"], [0.5, "#1D4ED8"], [1.0, "#38BDF8"]],
            showscale=False,
        )
    )
    fig.update_xaxes(title_text="Predicted Label")
    fig.update_yaxes(title_text="Actual Label", autorange="reversed")
    return _apply_fintech_layout(fig, f"Confusion Matrix — {model_name}", height=360)


def plot_roc_curves(eval_artifacts: dict[str, Any]) -> go.Figure:
    """Plot overlaid ROC curves for all trained models."""
    fig = go.Figure()
    palette = ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA"]

    for idx, (model_key, artifact) in enumerate(eval_artifacts.items()):
        curves = artifact["curves"]
        fig.add_trace(
            go.Scatter(
                x=curves["fpr"],
                y=curves["tpr"],
                mode="lines",
                name=f"{artifact['model_name']} (AUC = {artifact['roc_auc']:.4f})",
                line=dict(width=2.5, color=palette[idx % len(palette)]),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color="#64748B", width=1.5),
        )
    )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate (Recall)")
    return _apply_fintech_layout(fig, "ROC Curves Across Models", height=400)


def plot_pr_curves(eval_artifacts: dict[str, Any]) -> go.Figure:
    """Plot overlaid Precision-Recall curves (critical for imbalanced fraud detection)."""
    fig = go.Figure()
    palette = ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA"]

    for idx, (model_key, artifact) in enumerate(eval_artifacts.items()):
        curves = artifact["curves"]
        fig.add_trace(
            go.Scatter(
                x=curves["recall_curve"],
                y=curves["precision_curve"],
                mode="lines",
                name=f"{artifact['model_name']} (PR-AUC = {artifact['pr_auc']:.4f})",
                line=dict(width=2.5, color=palette[idx % len(palette)]),
            )
        )

    fig.update_xaxes(title_text="Recall")
    fig.update_yaxes(title_text="Precision")
    return _apply_fintech_layout(fig, "Precision-Recall Curves Across Models", height=400)


def plot_model_comparison(results_df: pd.DataFrame) -> go.Figure:
    """Plot grouped bar chart comparing Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC."""
    metric_cols = [
        ("precision_score", "Precision"),
        ("recall_score", "Recall"),
        ("f1_score", "F1 Score"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("accuracy", "Accuracy"),
    ]
    # Support both DB column names and metadata JSON keys
    normalized = results_df.copy()
    if "precision" in normalized.columns and "precision_score" not in normalized.columns:
        normalized["precision_score"] = normalized["precision"]
    if "recall" in normalized.columns and "recall_score" not in normalized.columns:
        normalized["recall_score"] = normalized["recall"]

    melted_rows = []
    for _, row in normalized.iterrows():
        for col_key, label in metric_cols:
            if col_key in normalized.columns:
                melted_rows.append(
                    {
                        "Model": row["model_name"],
                        "Metric": label,
                        "Score": float(row[col_key]),
                    }
                )

    chart_df = pd.DataFrame(melted_rows)
    fig = px.bar(
        chart_df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_sequence=["#38BDF8", "#10B981", "#F59E0B", "#818CF8"],
    )
    fig.update_yaxes(range=[0, 1.05], title_text="Score")
    fig.update_xaxes(title_text="")
    return _apply_fintech_layout(fig, "Model Performance Comparison", height=410)
