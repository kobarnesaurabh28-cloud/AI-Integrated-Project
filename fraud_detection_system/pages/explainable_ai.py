"""Explainable AI (SHAP) page for global and individual transaction interpretability."""

import matplotlib.pyplot as plt
import streamlit as st

from src.database import get_prediction_history, get_transaction_features_by_id
from src.explainability import (
    compute_global_shap,
    explain_single_prediction,
    load_shap_reference,
    plot_global_importance_plotly,
    plot_local_contributions_plotly,
    render_shap_summary_matplotlib,
)
from src.prediction import (
    ModelNotTrainedError,
    load_model_artifact,
    load_training_metadata,
)
from utils.config import MODEL_DISPLAY_NAMES


def render() -> None:
    st.markdown(
        """
        <div class="page-hero">
            <h1>Explainable AI (SHAP Interpretability)</h1>
            <p>Understand global model behavior and individual transaction feature attributions using SHapley Additive exPlanations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "**Important Analytical Disclaimer:** Feature importance and SHAP attributions explain how each feature "
        "contributed to the machine learning model's predicted probability. **High feature importance does NOT prove "
        "fraud causation** — anonymized PCA components and transaction attributes capture statistical patterns, not legal intent."
    )

    metadata = load_training_metadata()
    shap_ref = load_shap_reference()

    if metadata is None or shap_ref is None:
        st.error(
            "Trained models and SHAP reference samples are not available yet. "
            "Please train the models on **Model Performance** first."
        )
        return

    model_options = {"best": f"Best Model ({metadata.get('best_model_name', 'Auto')})"}
    for key, name in MODEL_DISPLAY_NAMES.items():
        model_options[key] = name

    selected_key = st.selectbox(
        "Model to Explain",
        options=list(model_options.keys()),
        format_func=lambda k: model_options[k],
        key="xai_model_select",
    )

    try:
        pipeline, resolved_name = load_model_artifact(model_key=selected_key)
    except ModelNotTrainedError as exc:
        st.error(str(exc))
        return

    tab_global, tab_local = st.tabs(["Global Feature Importance & Summary", "Individual Transaction Explanation"])

    with tab_global:
        st.markdown(f"Computing global SHAP values across **{len(shap_ref['sample']):,}** stratified evaluation transactions for **{resolved_name}**.")
        with st.spinner("Computing SHAP summary attributions..."):
            global_res = compute_global_shap(
                pipeline=pipeline,
                sample_df=shap_ref["sample"],
                background_df=shap_ref["background"],
            )

        c1, c2 = st.columns([1.15, 0.85])
        with c1:
            st.plotly_chart(plot_global_importance_plotly(global_res["importance_df"], top_n=15), use_container_width=True)
        with c2:
            st.markdown("**Ranked Feature Importance Table**")
            st.dataframe(
                global_res["importance_df"].head(15).style.format(
                    {"Mean_Abs_SHAP": "{:.5f}", "Mean_Signed_SHAP": "{:+.5f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("### SHAP Summary Beeswarm Plot")
        st.caption("Each dot represents one transaction. Red indicates higher feature values; blue indicates lower values.")
        fig_beeswarm = render_shap_summary_matplotlib(
            global_res["shap_values"],
            global_res["X_transformed"],
            max_display=15,
        )
        st.pyplot(fig_beeswarm, use_container_width=True)
        plt.close(fig_beeswarm)

    with tab_local:
        history_df = get_prediction_history(limit=250)
        source_choice = st.radio(
            "Select Transaction Source",
            options=["Stored Prediction History (SQLite)", "Held-out Evaluation Sample"],
            horizontal=True,
        )

        tx_df = None
        tx_label = ""

        if source_choice == "Stored Prediction History (SQLite)":
            if history_df.empty:
                st.info("No stored transactions found in SQLite yet. Score a transaction or switch to Held-out Evaluation Sample.")
            else:
                tx_options = {
                    row["transaction_id"]: f"{row['transaction_id']} | {row['predicted_class']} ({row['fraud_probability']:.2%}) | ${row['Amount']:.2f}"
                    for _, row in history_df.iterrows()
                }
                chosen_tx_id = st.selectbox(
                    "Choose Stored Transaction",
                    options=list(tx_options.keys()),
                    format_func=lambda tid: tx_options[tid],
                )
                tx_df = get_transaction_features_by_id(chosen_tx_id)
                tx_label = chosen_tx_id
        else:
            sample_df = shap_ref["sample"]
            chosen_idx = st.number_input(
                "Evaluation Sample Row Index",
                min_value=0,
                max_value=len(sample_df) - 1,
                value=0,
                step=1,
            )
            tx_df = sample_df.iloc[[int(chosen_idx)]].copy()
            tx_label = f"Eval Sample #{int(chosen_idx)}"

        if tx_df is not None:
            with st.spinner("Calculating per-feature SHAP explanation..."):
                local_res = explain_single_prediction(
                    pipeline=pipeline,
                    transaction_df=tx_df,
                    background_df=shap_ref["background"],
                    top_n=14,
                )

            pred_prob = float(pipeline.predict_proba(tx_df)[:, 1][0])
            st.metric(f"Predicted Fraud Probability ({resolved_name})", f"{pred_prob:.2%}")

            st.plotly_chart(
                plot_local_contributions_plotly(
                    local_res["top_contributions_df"],
                    title=f"Feature Attribution Breakdown — {tx_label}",
                ),
                use_container_width=True,
            )

            col_up, col_down = st.columns(2)
            with col_up:
                st.markdown("**Factors Increasing Risk Score**")
                st.dataframe(
                    local_res["top_risk_drivers"][["Feature", "Raw_Value", "SHAP_Contribution"]],
                    use_container_width=True,
                    hide_index=True,
                )
            with col_down:
                st.markdown("**Factors Decreasing Risk Score**")
                st.dataframe(
                    local_res["top_safe_drivers"][["Feature", "Raw_Value", "SHAP_Contribution"]],
                    use_container_width=True,
                    hide_index=True,
                )
