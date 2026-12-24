"""Interactive single-transaction fraud prediction page with SHAP explanation."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.database import save_prediction_record
from src.explainability import (
    explain_single_prediction,
    load_shap_reference,
    plot_local_contributions_plotly,
)
from src.prediction import (
    ModelNotTrainedError,
    load_model_artifact,
    load_training_metadata,
    predict_single_transaction,
)
from utils.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    FEATURE_COLUMNS,
    MODEL_DISPLAY_NAMES,
    PCA_FEATURES,
)
from utils.helpers import format_percentage, get_risk_badge_html


def _init_tx_session_defaults() -> None:
    if "tx_inputs" not in st.session_state:
        st.session_state["tx_inputs"] = {col: 0.0 for col in FEATURE_COLUMNS}
        st.session_state["tx_inputs"]["Amount"] = 125.00


def render() -> None:
    _init_tx_session_defaults()

    st.markdown(
        """
        <div class="page-hero">
            <h1>Real-Time Transaction Fraud Prediction</h1>
            <p>Score an individual financial transaction, evaluate calibrated risk thresholds, and inspect per-feature SHAP explanations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    low_th = float(st.session_state.get("low_threshold", DEFAULT_LOW_THRESHOLD))
    high_th = float(st.session_state.get("high_threshold", DEFAULT_HIGH_THRESHOLD))

    metadata = load_training_metadata()
    if metadata is None:
        st.error(
            "No trained model is currently available. Please navigate to **Model Performance** "
            "and train the machine learning models before running predictions."
        )
        return

    # Model selection & active risk policy summary
    col_cfg1, col_cfg2 = st.columns([1.2, 1.8])
    with col_cfg1:
        model_options = {"best": f"Best Model ({metadata.get('best_model_name', 'Auto')})"}
        for key, name in MODEL_DISPLAY_NAMES.items():
            model_options[key] = name
        selected_key = st.selectbox(
            "Scoring Model",
            options=list(model_options.keys()),
            format_func=lambda k: model_options[k],
        )

    with col_cfg2:
        st.info(
            f"**Active Risk Thresholds:** Low Risk `< {low_th:.0%}` (Legitimate) | "
            f"Medium Risk `{low_th:.0%} – {high_th:.0%}` (Suspicious) | "
            f"High Risk `>= {high_th:.0%}` (Potentially Fraudulent). "
            "Customize thresholds anytime in **Settings / About**."
        )

    # Optional CSV row loader for convenient testing with real dataset rows
    with st.expander("Optional: Populate Inputs from a Dataset Row (CSV)", expanded=False):
        st.caption(
            "Load an actual row from a CSV file (or local data/creditcard.csv if present) into the input fields below."
        )
        row_source = st.file_uploader("Upload CSV to pick a transaction row", type=["csv"], key="single_row_csv")
        local_csv_exists = DEFAULT_DATASET_PATH.exists()

        df_preview = None
        if row_source is not None:
            try:
                row_source.seek(0)
                df_preview = pd.read_csv(row_source, nrows=250)
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
        elif local_csv_exists and st.checkbox("Use local data/creditcard.csv (first 250 rows)", value=False):
            df_preview = pd.read_csv(DEFAULT_DATASET_PATH, nrows=250)

        if df_preview is not None and not df_preview.empty:
            missing_cols = [c for c in FEATURE_COLUMNS if c not in df_preview.columns]
            if missing_cols:
                st.warning(f"CSV is missing required feature columns: {', '.join(missing_cols[:5])}")
            else:
                max_idx = len(df_preview) - 1
                chosen_idx = st.number_input("Row index to load", min_value=0, max_value=max_idx, value=0, step=1)
                if st.button("Populate Form from Selected Row"):
                    selected_row = df_preview.iloc[int(chosen_idx)]
                    st.session_state["tx_inputs"] = {col: float(selected_row[col]) for col in FEATURE_COLUMNS}
                    st.success(f"Loaded row #{int(chosen_idx)} into the transaction form.")
                    st.rerun()

    col_btn_reset, col_btn_save = st.columns([1, 2])
    with col_btn_reset:
        if st.button("Reset Features to Neutral (0.0)"):
            st.session_state["tx_inputs"] = {col: 0.0 for col in FEATURE_COLUMNS}
            st.session_state["tx_inputs"]["Amount"] = 50.0
            st.rerun()
    with col_btn_save:
        save_to_db = st.checkbox("Persist prediction to SQLite history", value=True)

    # Transaction Input Form
    with st.form("single_transaction_form"):
        st.subheader("Core Transaction Attributes")
        core_c1, core_c2 = st.columns(2)
        with core_c1:
            time_val = st.number_input(
                "Time (seconds elapsed since first transaction)",
                min_value=0.0,
                value=float(st.session_state["tx_inputs"]["Time"]),
                step=10.0,
                format="%.2f",
            )
        with core_c2:
            amount_val = st.number_input(
                "Transaction Amount ($)",
                min_value=0.0,
                value=float(st.session_state["tx_inputs"]["Amount"]),
                step=5.0,
                format="%.2f",
            )

        with st.expander("PCA Anonymized Features (V1 – V28)", expanded=True):
            tab1, tab2 = st.tabs(["V1 – V14", "V15 – V28"])
            v_inputs: dict[str, float] = {}

            with tab1:
                cols_a = st.columns(4)
                for idx, feat in enumerate(PCA_FEATURES[:14]):
                    with cols_a[idx % 4]:
                        v_inputs[feat] = st.number_input(
                            feat,
                            value=float(st.session_state["tx_inputs"][feat]),
                            step=0.1,
                            format="%.4f",
                            key=f"input_{feat}",
                        )

            with tab2:
                cols_b = st.columns(4)
                for idx, feat in enumerate(PCA_FEATURES[14:]):
                    with cols_b[idx % 4]:
                        v_inputs[feat] = st.number_input(
                            feat,
                            value=float(st.session_state["tx_inputs"][feat]),
                            step=0.1,
                            format="%.4f",
                            key=f"input_{feat}",
                        )

        submitted = st.form_submit_button("Analyze Transaction Risk", type="primary", use_container_width=True)

    if submitted:
        tx_payload = {"Time": time_val, "Amount": amount_val, **v_inputs}
        st.session_state["tx_inputs"] = tx_payload

        try:
            with st.spinner("Running ML inference and computing SHAP feature attributions..."):
                result = predict_single_transaction(
                    transaction_data=tx_payload,
                    model_key=selected_key,
                    low_threshold=low_th,
                    high_threshold=high_th,
                )

                if save_to_db:
                    save_prediction_record(
                        transaction_data=tx_payload,
                        prediction_result=result,
                        source="single_prediction",
                    )

                pipeline, _ = load_model_artifact(model_key=selected_key)
                shap_ref = load_shap_reference()
                bg_df = shap_ref["background"] if shap_ref else None
                explanation = explain_single_prediction(
                    pipeline=pipeline,
                    transaction_df=result["input_df"],
                    background_df=bg_df,
                    top_n=12,
                )

            panel_cls = {
                "Low Risk": "result-panel-low",
                "Medium Risk": "result-panel-medium",
                "High Risk": "result-panel-high",
            }[result["risk_level"]]

            st.markdown(
                f"""
                <div class="result-panel {panel_cls}">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">
                        <div>
                            <div style="font-size:0.8rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em;">
                                Transaction Assessment · {result['transaction_id']}
                            </div>
                            <h2 style="margin:0.25rem 0; color:#FFFFFF;">{result['predicted_class']}</h2>
                        </div>
                        <div>{get_risk_badge_html(result['risk_level'])}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Fraud Probability", format_percentage(result["fraud_probability"]))
            m2.metric("Risk Level", result["risk_level"])
            m3.metric("Confidence Score", format_percentage(result["confidence_score"]))
            m4.metric("Scoring Model", result["model_name"])

            if result["is_low_confidence"]:
                st.warning(
                    "**Low-Confidence / Borderline Prediction Warning:** "
                    "This transaction sits near a decision threshold or within the Medium Risk uncertainty band. "
                    "Manual analyst review is recommended."
                )

            if save_to_db:
                st.success(f"Prediction recorded in SQLite under Transaction ID `{result['transaction_id']}`.")

            st.markdown("### Prediction Explanation (SHAP)")
            st.plotly_chart(
                plot_local_contributions_plotly(
                    explanation["top_contributions_df"],
                    title=f"Top Feature Contributions — {result['transaction_id']}",
                ),
                use_container_width=True,
            )

            exp_c1, exp_c2 = st.columns(2)
            with exp_c1:
                st.markdown("**Top Risk-Increasing Features**")
                if explanation["top_risk_drivers"].empty:
                    st.caption("No features pushed risk upward for this transaction.")
                else:
                    st.dataframe(
                        explanation["top_risk_drivers"][["Feature", "Raw_Value", "SHAP_Contribution"]],
                        use_container_width=True,
                        hide_index=True,
                    )
            with exp_c2:
                st.markdown("**Top Risk-Decreasing Features**")
                if explanation["top_safe_drivers"].empty:
                    st.caption("No features pushed risk downward for this transaction.")
                else:
                    st.dataframe(
                        explanation["top_safe_drivers"][["Feature", "Raw_Value", "SHAP_Contribution"]],
                        use_container_width=True,
                        hide_index=True,
                    )

            st.caption(
                "Disclaimer: SHAP values quantify how features contributed to the model's mathematical output; "
                "high feature importance does not prove fraud causation."
            )

        except ModelNotTrainedError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
