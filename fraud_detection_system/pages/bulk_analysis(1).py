"""Bulk CSV transaction upload, validation, filtering, database saving, and export."""

import streamlit as st

from src.data_preprocessing import DatasetValidationError, load_csv_data
from src.database import save_bulk_predictions
from src.prediction import (
    ModelNotTrainedError,
    load_training_metadata,
    predict_bulk_transactions,
)
from utils.config import (
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    MODEL_DISPLAY_NAMES,
    PREDICTION_LABELS,
    RISK_LEVELS,
)
from utils.helpers import format_currency


def _highlight_risk_rows(row):
    """Apply subtle background highlights to high-risk and suspicious transactions."""
    pred = row.get("Predicted_Class", "")
    if pred == "Potentially Fraudulent":
        return ["background-color: rgba(239, 68, 68, 0.22); color: #FEE2E2;" for _ in row]
    if pred == "Suspicious":
        return ["background-color: rgba(245, 158, 11, 0.18); color: #FEF3C7;" for _ in row]
    return ["" for _ in row]


def render() -> None:
    st.markdown(
        """
        <div class="page-hero">
            <h1>Bulk Transaction Fraud Analysis</h1>
            <p>Upload transaction CSV files, score thousands of records using trained ML pipelines, highlight high-risk anomalies, and export audited results.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metadata = load_training_metadata()
    if metadata is None:
        st.error(
            "No trained model found. Please visit **Model Performance** to train the ML pipeline before running bulk scoring."
        )
        return

    low_th = float(st.session_state.get("low_threshold", DEFAULT_LOW_THRESHOLD))
    high_th = float(st.session_state.get("high_threshold", DEFAULT_HIGH_THRESHOLD))

    c_mod, c_info = st.columns([1.2, 1.8])
    with c_mod:
        model_options = {"best": f"Best Model ({metadata.get('best_model_name', 'Auto')})"}
        for key, name in MODEL_DISPLAY_NAMES.items():
            model_options[key] = name
        selected_key = st.selectbox(
            "Model for Bulk Inference",
            options=list(model_options.keys()),
            format_func=lambda k: model_options[k],
            key="bulk_model_select",
        )
    with c_info:
        st.info(
            "Required CSV columns: `Time`, `V1`–`V28`, `Amount`. "
            "Optional columns such as `Transaction_ID` or `Date`/`Timestamp` are automatically preserved."
        )

    uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"], key="bulk_csv_uploader")

    if uploaded_file is not None:
        if st.button("Run Bulk Fraud Detection", type="primary"):
            try:
                with st.spinner("Validating CSV and scoring transactions..."):
                    cleaned_df, load_stats = load_csv_data(uploaded_file, require_target=False)
                    scored_df, _, used_model_name = predict_bulk_transactions(
                        cleaned_df,
                        model_key=selected_key,
                        low_threshold=low_th,
                        high_threshold=high_th,
                    )
                st.session_state["bulk_scored_df"] = scored_df
                st.session_state["bulk_stats"] = load_stats
                st.session_state["bulk_model_name"] = used_model_name
                st.session_state["bulk_saved"] = False
                st.success(f"Successfully analyzed {len(scored_df):,} transactions using {used_model_name}.")
            except DatasetValidationError as exc:
                st.error(f"CSV Validation Error: {exc}")
                return
            except ModelNotTrainedError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"Unexpected error during bulk scoring: {exc}")
                return

    if "bulk_scored_df" in st.session_state:
        scored_df = st.session_state["bulk_scored_df"]
        load_stats = st.session_state.get("bulk_stats", {})
        used_model_name = st.session_state.get("bulk_model_name", "Best Model")

        # Data quality notice
        st.caption(
            f"Validation summary — Initial rows: {load_stats.get('initial_rows', len(scored_df)):,} | "
            f"Duplicates removed: {load_stats.get('duplicates_removed', 0):,} | "
            f"Missing values imputed in pipeline: {load_stats.get('missing_values_found', 0):,}"
        )

        # Batch KPIs
        total_n = len(scored_df)
        fraud_n = int((scored_df["Predicted_Class"] == "Potentially Fraudulent").sum())
        susp_n = int((scored_df["Predicted_Class"] == "Suspicious").sum())
        legit_n = int((scored_df["Predicted_Class"] == "Legitimate").sum())
        flagged_amt = float(
            scored_df.loc[scored_df["Predicted_Class"] != "Legitimate", "Amount"].sum()
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Analyzed Rows", f"{total_n:,}")
        k2.metric("Legitimate", f"{legit_n:,}")
        k3.metric("Suspicious", f"{susp_n:,}")
        k4.metric("Potentially Fraudulent", f"{fraud_n:,}")
        k5.metric("Flagged Volume", format_currency(flagged_amt))

        # Filters
        f1, f2, f3 = st.columns([1.2, 1.2, 1.2])
        with f1:
            selected_preds = st.multiselect(
                "Filter by Prediction",
                options=list(PREDICTION_LABELS),
                default=list(PREDICTION_LABELS),
            )
        with f2:
            selected_risks = st.multiselect(
                "Filter by Risk Level",
                options=list(RISK_LEVELS),
                default=list(RISK_LEVELS),
            )
        with f3:
            sort_desc = st.checkbox("Sort highest fraud probability first", value=True)

        filtered = scored_df[
            scored_df["Predicted_Class"].isin(selected_preds)
            & scored_df["Risk_Level"].isin(selected_risks)
        ].copy()

        if sort_desc:
            filtered = filtered.sort_values("Fraud_Probability", ascending=False)

        display_cols = [
            col
            for col in [
                "Transaction_ID",
                "tx_timestamp",
                "Time",
                "Amount",
                "Fraud_Probability",
                "Predicted_Class",
                "Risk_Level",
                "Confidence_Score",
                "Low_Confidence_Flag",
            ]
            if col in filtered.columns
        ]

        st.markdown(f"Showing **{len(filtered):,}** of **{total_n:,}** scored transactions:")
        preview_limit = min(len(filtered), 500)
        if len(filtered) > 500:
            st.caption("Displaying top 500 rows in table for browser responsiveness; full filtered results are included in CSV export.")

        styled_view = filtered[display_cols].head(preview_limit).style.apply(_highlight_risk_rows, axis=1)
        st.dataframe(styled_view, use_container_width=True, hide_index=True)

        # Save to SQLite & Download CSV
        act1, act2 = st.columns(2)
        with act1:
            already_saved = st.session_state.get("bulk_saved", False)
            if st.button(
                "Saved to SQLite Database" if already_saved else "Save Batch Results to Database",
                disabled=already_saved,
                use_container_width=True,
            ):
                inserted = save_bulk_predictions(scored_df, model_name=used_model_name, source="bulk_csv")
                st.session_state["bulk_saved"] = True
                st.success(f"Stored {inserted:,} scored transactions in SQLite.")

        with act2:
            csv_bytes = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Filtered Results (CSV)",
                data=csv_bytes,
                file_name="fraud_detection_results.csv",
                mime="text/csv",
                use_container_width=True,
            )
