"""Overview Dashboard page powered by real SQLite predictions and trained model metrics."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.database import get_dashboard_summary, get_latest_model_info, get_prediction_history
from src.evaluation import plot_model_comparison
from utils.helpers import format_currency, format_percentage


def _style_fig(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 27, 46, 0.65)",
        font=dict(color="#CBD5E1", family="Inter, sans-serif"),
        height=height,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(
            bgcolor="rgba(10, 17, 32, 0.7)",
            bordercolor="rgba(148, 163, 184, 0.2)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)")
    return fig


def _render_kpi_card(label: str, value: str, delta: str, accent_class: str) -> str:
    return f"""
    <div class="kpi-card {accent_class}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-delta">{delta}</div>
    </div>
    """


def render() -> None:
    st.markdown(
        """
        <div class="page-hero">
            <h1>Executive Fraud Analytics Dashboard</h1>
            <p>Real-time portfolio telemetry derived strictly from analyzed transactions in SQLite and trained ML model evaluations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = get_dashboard_summary()
    history_df = get_prediction_history(limit=10000)
    model_info_df = get_latest_model_info()

    # 6 Core KPI Cards
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            _render_kpi_card(
                "Total Transactions",
                f"{summary['total_transactions']:,}",
                "Scored & stored in SQLite",
                "kpi-accent-blue",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _render_kpi_card(
                "Legitimate Transactions",
                f"{summary['legitimate_count']:,}",
                "Low-risk cleared activity",
                "kpi-accent-low",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _render_kpi_card(
                "Fraudulent Transactions",
                f"{summary['fraudulent_count']:,}",
                f"+ {summary['suspicious_count']:,} suspicious flagged",
                "kpi-accent-high",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown(
            _render_kpi_card(
                "Fraud Detection Rate",
                format_percentage(summary["fraud_detection_rate"]),
                f"Total flagged rate: {format_percentage(summary['flagged_rate'])}",
                "kpi-accent-medium",
            ),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            _render_kpi_card(
                "High-Risk Transactions",
                f"{summary['high_risk_count']:,}",
                f"Avg probability: {format_percentage(summary['avg_probability'])}",
                "kpi-accent-high",
            ),
            unsafe_allow_html=True,
        )
    with c6:
        st.markdown(
            _render_kpi_card(
                "Total Transaction Amount",
                format_currency(summary["total_amount"]),
                "Cumulative analyzed volume",
                "kpi-accent-blue",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    if history_df.empty:
        st.info(
            "No scored transactions are stored in the database yet. "
            "Train models on **Model Performance**, then run single predictions on **Fraud Prediction** "
            "or upload a batch CSV on **Bulk Transaction Analysis** to populate live analytics."
        )
    else:
        color_map_class = {
            "Legitimate": "#10B981",
            "Suspicious": "#F59E0B",
            "Potentially Fraudulent": "#EF4444",
        }
        color_map_risk = {
            "Low Risk": "#10B981",
            "Medium Risk": "#F59E0B",
            "High Risk": "#EF4444",
        }

        col_left, col_right = st.columns(2)

        with col_left:
            class_counts = (
                history_df["predicted_class"]
                .value_counts()
                .rename_axis("Predicted Class")
                .reset_index(name="Count")
            )
            fig_class = px.bar(
                class_counts,
                x="Predicted Class",
                y="Count",
                color="Predicted Class",
                color_discrete_map=color_map_class,
                text_auto=True,
            )
            st.plotly_chart(_style_fig(fig_class, "Fraud vs Legitimate Transactions"), use_container_width=True)

        with col_right:
            risk_counts = (
                history_df["risk_level"]
                .value_counts()
                .rename_axis("Risk Level")
                .reset_index(name="Count")
            )
            fig_risk = px.pie(
                risk_counts,
                names="Risk Level",
                values="Count",
                hole=0.52,
                color="Risk Level",
                color_discrete_map=color_map_risk,
            )
            st.plotly_chart(_style_fig(fig_risk, "Risk Level Distribution"), use_container_width=True)

        col_left2, col_right2 = st.columns(2)

        with col_left2:
            fig_dist = px.histogram(
                history_df,
                x="fraud_probability",
                nbins=25,
                color="risk_level",
                color_discrete_map=color_map_risk,
                labels={"fraud_probability": "Fraud Probability"},
            )
            st.plotly_chart(_style_fig(fig_dist, "Fraud Probability Distribution"), use_container_width=True)

        with col_right2:
            fig_amount = px.box(
                history_df,
                x="predicted_class",
                y="Amount",
                color="predicted_class",
                color_discrete_map=color_map_class,
                points="outliers",
                labels={"predicted_class": "Predicted Class", "Amount": "Transaction Amount ($)"},
            )
            st.plotly_chart(_style_fig(fig_amount, "Transaction Amount Analysis by Class"), use_container_width=True)

        # Monthly Transaction Trends — strictly rendered ONLY when valid calendar timestamps exist
        if "tx_timestamp" in history_df.columns and history_df["tx_timestamp"].notna().any():
            dated = history_df.dropna(subset=["tx_timestamp"]).copy()
            dated["parsed_date"] = dated["tx_timestamp"].astype("datetime64[ns]")
            dated["Month"] = dated["parsed_date"].dt.to_period("M").astype(str)
            monthly = (
                dated.groupby(["Month", "predicted_class"], as_index=False)
                .agg(Transactions=("transaction_id", "count"), Total_Amount=("Amount", "sum"))
                .sort_values("Month")
            )
            fig_monthly = px.line(
                monthly,
                x="Month",
                y="Transactions",
                color="predicted_class",
                markers=True,
                color_discrete_map=color_map_class,
            )
            st.plotly_chart(_style_fig(fig_monthly, "Monthly Transaction Trends"), use_container_width=True)
        else:
            st.markdown(
                """
                <div class="section-card">
                    <h3>Monthly Transaction Trends</h3>
                    <p style="color:#94A3B8; margin:0;">
                        Monthly trend visualization is automatically enabled when analyzed transactions include a valid
                        <code>Date</code> or <code>Timestamp</code> column. The standard Kaggle Credit Card dataset
                        provides relative elapsed seconds (<code>Time</code>) without calendar dates.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Model Performance Comparison section
    st.markdown("### Model Performance Comparison")
    if model_info_df.empty:
        st.warning(
            "No trained ML models recorded yet. Visit **Model Performance** to train Logistic Regression, "
            "Decision Tree, Random Forest, and XGBoost on your dataset."
        )
    else:
        st.plotly_chart(plot_model_comparison(model_info_df), use_container_width=True)
