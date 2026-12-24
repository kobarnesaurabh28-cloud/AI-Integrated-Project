"""Main Streamlit application entry point with custom fintech sidebar navigation."""

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is always importable regardless of launch working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pages import (
    bulk_analysis,
    dashboard,
    explainable_ai,
    history,
    model_performance,
    prediction,
    settings_about,
)
from src.database import init_db
from src.prediction import load_training_metadata
from utils.config import CSS_PATH, DEFAULT_HIGH_THRESHOLD, DEFAULT_LOW_THRESHOLD
from utils.helpers import load_css


st.set_page_config(
    page_title="AI-Powered Intelligent Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    init_db()

    if "low_threshold" not in st.session_state:
        st.session_state["low_threshold"] = DEFAULT_LOW_THRESHOLD
    if "high_threshold" not in st.session_state:
        st.session_state["high_threshold"] = DEFAULT_HIGH_THRESHOLD

    css = load_css(CSS_PATH)
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    metadata = load_training_metadata()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-header">
                <div class="brand-title">🛡️ FraudGuard AI</div>
                <div class="brand-subtitle">Intelligent Risk Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_items = {
            "Overview Dashboard": "📊 Overview Dashboard",
            "Fraud Prediction": "🔍 Fraud Prediction",
            "Bulk Transaction Analysis": "📂 Bulk Transaction Analysis",
            "Transaction History": "🗄️ Transaction History",
            "Model Performance": "📈 Model Performance",
            "Explainable AI": "🧠 Explainable AI",
            "Settings / About": "⚙️ Settings / About",
        }

        selected_page = st.radio(
            "Navigation",
            options=list(nav_items.keys()),
            format_func=lambda key: nav_items[key],
            label_visibility="collapsed",
        )

        st.markdown("---")
        if metadata:
            st.markdown(
                f"""
                <div style="font-size:0.8rem; color:#CBD5E1; line-height:1.5;">
                    <div style="color:#38BDF8; font-weight:600; margin-bottom:0.2rem;">ACTIVE ML MODEL</div>
                    <div><strong>{metadata['best_model_name']}</strong></div>
                    <div style="color:#94A3B8;">Strategy: {metadata['imbalance_strategy']}</div>
                    <div style="color:#94A3B8;">Score: {metadata['best_selection_score']:.4f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="font-size:0.8rem; color:#FBBF24; line-height:1.45;">
                    <strong>No Model Trained</strong><br>
                    Open <em>Model Performance</em> to train on your CSV dataset.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="sidebar-footer" style="margin-top:1.2rem;">
                Educational &amp; Portfolio Prototype.<br>
                Not for production banking use.
            </div>
            """,
            unsafe_allow_html=True,
        )

    page_router = {
        "Overview Dashboard": dashboard.render,
        "Fraud Prediction": prediction.render,
        "Bulk Transaction Analysis": bulk_analysis.render,
        "Transaction History": history.render,
        "Model Performance": model_performance.render,
        "Explainable AI": explainable_ai.render,
        "Settings / About": settings_about.render,
    }
    page_router[selected_page]()


if __name__ == "__main__":
    main()
