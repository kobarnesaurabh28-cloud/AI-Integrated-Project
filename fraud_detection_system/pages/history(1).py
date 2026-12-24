"""Transaction History page backed by SQLite prediction logs."""

import streamlit as st

from src.database import get_prediction_history
from utils.config import PREDICTION_LABELS, RISK_LEVELS
from utils.helpers import format_currency, format_percentage


def render() -> None:
    st.markdown(
        """
        <div class="page-hero">
            <h1>Transaction & Prediction Audit History</h1>
            <p>Inspect persisted fraud scoring records stored safely in SQLite without sensitive payment card identifiers.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.3, 0.8])
    with f1:
        pred_filter = st.selectbox("Predicted Class", ["All", *PREDICTION_LABELS])
    with f2:
        risk_filter = st.selectbox("Risk Level", ["All", *RISK_LEVELS])
    with f3:
        tx_search = st.text_input("Search Transaction ID", placeholder="e.g. TXN- or BULK-")
    with f4:
        row_limit = st.number_input("Max Rows", min_value=50, max_value=10000, value=500, step=50)

    df = get_prediction_history(
        limit=int(row_limit),
        predicted_class=pred_filter,
        risk_level=risk_filter,
    )

    if tx_search.strip():
        df = df[df["transaction_id"].str.contains(tx_search.strip(), case=False, na=False)]

    if df.empty:
        st.info("No matching prediction records found in SQLite.")
        return

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Records Loaded", f"{len(df):,}")
    s2.metric("Flagged (Suspicious + Fraud)", f"{int((df['predicted_class'] != 'Legitimate').sum()):,}")
    s3.metric("Avg Fraud Probability", format_percentage(float(df["fraud_probability"].mean())))
    s4.metric("Filtered Volume", format_currency(float(df["Amount"].sum())))

    display_df = df.copy()
    display_df["is_low_confidence"] = display_df["is_low_confidence"].astype(bool)

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    csv_data = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export History CSV",
        data=csv_data,
        file_name="prediction_history_export.csv",
        mime="text/csv",
    )
