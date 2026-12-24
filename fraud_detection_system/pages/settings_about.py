"""Settings, configurable risk thresholds, database management, and system documentation."""

import streamlit as st

from src.database import clear_prediction_history, get_dashboard_summary
from utils.config import (
    DB_PATH,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    KAGGLE_DATASET_URL,
)


def render() -> None:
    st.markdown(
        """
        <div class="page-hero">
            <h1>System Settings & Architecture Overview</h1>
            <p>Configure fraud risk probability thresholds, manage SQLite storage, and review system safeguards.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Risk Threshold Configuration")
    st.caption(
        "Risk thresholds govern how continuous ML probabilities in [0.0, 1.0] map to "
        "`Legitimate (Low Risk)`, `Suspicious (Medium Risk)`, and `Potentially Fraudulent (High Risk)`."
    )

    current_low = float(st.session_state.get("low_threshold", DEFAULT_LOW_THRESHOLD))
    current_high = float(st.session_state.get("high_threshold", DEFAULT_HIGH_THRESHOLD))

    c1, c2 = st.columns(2)
    with c1:
        new_low = st.slider(
            "Low Risk Upper Bound (Legitimate < threshold)",
            min_value=0.05,
            max_value=0.60,
            value=current_low,
            step=0.05,
        )
    with c2:
        min_high = max(new_low + 0.05, 0.20)
        new_high = st.slider(
            "High Risk Lower Bound (Potentially Fraudulent >= threshold)",
            min_value=float(round(min_high, 2)),
            max_value=0.95,
            value=max(current_high, float(round(min_high, 2))),
            step=0.05,
        )

    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("Apply Threshold Policy", type="primary", use_container_width=True):
            st.session_state["low_threshold"] = round(new_low, 2)
            st.session_state["high_threshold"] = round(new_high, 2)
            st.success(
                f"Updated active thresholds: Low Risk < {new_low:.0%}, "
                f"Medium Risk {new_low:.0%}–{new_high:.0%}, High Risk >= {new_high:.0%}."
            )
    with b2:
        if st.button("Reset to Defaults (30% / 70%)", use_container_width=True):
            st.session_state["low_threshold"] = DEFAULT_LOW_THRESHOLD
            st.session_state["high_threshold"] = DEFAULT_HIGH_THRESHOLD
            st.info("Restored default thresholds (Low < 30%, High >= 70%).")
            st.rerun()

    st.markdown("---")
    st.markdown("### SQLite Storage & Privacy Controls")
    summary = get_dashboard_summary()
    st.write(f"**Database File:** `{DB_PATH}`")
    st.write(f"**Stored Prediction Records:** `{summary['total_transactions']:,}`")
    st.caption(
        "Privacy Notice: Only anonymized transaction IDs, elapsed time, monetary amount, and anonymized PCA components (V1–V28) "
        "are persisted. Card numbers, CVVs, and personal customer identifiers are never stored."
    )

    if st.button("Clear All Prediction History"):
        clear_prediction_history()
        st.success("Cleared all transaction and prediction history records from SQLite.")
        st.rerun()

    st.markdown("---")
    st.markdown("### About This Platform")
    st.markdown(
        f"""
        **AI-Powered Intelligent Fraud Detection System** is an end-to-end educational & portfolio-grade financial
        machine learning platform built with **Python, Scikit-learn, XGBoost, Imbalanced-learn, SHAP, Plotly, SQLite, and Streamlit**.

        - **Zero Data Leakage:** Stratified train/test splitting happens strictly before `SimpleImputer`, `RobustScaler`, and `SMOTE` resampling.
        - **Imbalance-Aware Model Selection:** Evaluates models on Precision-Recall AUC, Recall, F1 Score, ROC-AUC, and Accuracy rather than Accuracy alone.
        - **Dataset Reference:** [Kaggle Credit Card Fraud Detection]({KAGGLE_DATASET_URL})
        - **Scope Disclaimer:** Designed strictly as an educational and portfolio prototype — not a certified production banking security system.
        """
    )
