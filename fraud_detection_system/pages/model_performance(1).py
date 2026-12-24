"""Model Training Console and Multi-Algorithm Evaluation Benchmark Page."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.data_preprocessing import (
    DatasetValidationError,
    generate_educational_synthetic_dataset,
    load_csv_data,
)
from src.database import get_latest_model_info
from src.evaluation import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_pr_curves,
    plot_roc_curves,
)
from src.model_training import train_and_evaluate_models
from src.prediction import load_training_metadata
from utils.config import (
    DATA_DIR,
    DEFAULT_DATASET_PATH,
    EVAL_ARTIFACTS_PATH,
    KAGGLE_DATASET_URL,
    MODEL_SELECTION_WEIGHTS,
    MODELS_DIR,
)


def _stratified_subsample(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    """Optionally reduce very large datasets while preserving exact class ratios."""
    if len(df) <= max_rows:
        return df
    fraud_df = df[df["Class"] == 1]
    legit_df = df[df["Class"] == 0]
    fraud_ratio = len(fraud_df) / len(df)
    n_fraud = max(10, min(len(fraud_df), int(round(max_rows * fraud_ratio))))
    n_legit = min(len(legit_df), max_rows - n_fraud)
    sampled = pd.concat(
        [
            fraud_df.sample(n=n_fraud, random_state=42),
            legit_df.sample(n=n_legit, random_state=42),
        ],
        ignore_index=True,
    )
    return sampled.sample(frac=1.0, random_state=42).reset_index(drop=True)


def render() -> None:
    st.markdown(
        """
        <div class="page-hero">
            <h1>ML Model Training & Evaluation Benchmark</h1>
            <p>Train Logistic Regression, Decision Tree, Random Forest, and XGBoost with leakage-free stratified splits and imbalanced learning pipelines.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Train / Retrain Machine Learning Models", expanded=True):
        st.markdown(
            f"""
            **Dataset Requirements:** Provide the Kaggle Credit Card Fraud Detection CSV
            ([mlg-ulb/creditcardfraud]({KAGGLE_DATASET_URL})) containing `Time`, `V1`–`V28`, `Amount`, and `Class` (`0 = Legitimate`, `1 = Fraudulent`).
            """
        )

        local_exists = DEFAULT_DATASET_PATH.exists()
        edu_sample_path = DATA_DIR / "educational_sample.csv"
        edu_exists = edu_sample_path.exists()

        source_options = ["Upload Labeled CSV"]
        if local_exists:
            source_options.insert(0, f"Use Local Kaggle Dataset ({DEFAULT_DATASET_PATH.name})")
        if edu_exists:
            source_options.append(f"Use Saved Educational Sample ({edu_sample_path.name})")

        data_source_choice = st.radio("Dataset Source", source_options, horizontal=True)

        uploaded_train_csv = None
        if data_source_choice == "Upload Labeled CSV":
            uploaded_train_csv = st.file_uploader(
                "Upload Labeled Training CSV (with Class column)",
                type=["csv"],
                key="train_csv_uploader",
            )
            if not local_exists:
                st.info(
                    f"No local `data/creditcard.csv` was found. Download `creditcard.csv` from Kaggle and place it in "
                    f"`{DEFAULT_DATASET_PATH}` or upload it above. "
                    "For quick educational testing without the 150 MB Kaggle download, you may optionally generate a labeled synthetic benchmark CSV below."
                )
                if st.button("Generate Educational Benchmark CSV (5,000 rows)"):
                    DATA_DIR.mkdir(parents=True, exist_ok=True)
                    syn_df = generate_educational_synthetic_dataset(n_samples=5000, fraud_ratio=0.025)
                    syn_df.to_csv(edu_sample_path, index=False)
                    st.success(f"Generated educational synthetic CSV at `{edu_sample_path}`. Select it above to run real ML training.")
                    st.rerun()

        cfg1, cfg2, cfg3 = st.columns(3)
        with cfg1:
            imbalance_strategy = st.selectbox(
                "Class Imbalance Handling (Training Only)",
                options=["class_weight", "smote"],
                format_func=lambda s: "Class Weights / scale_pos_weight" if s == "class_weight" else "SMOTE Oversampling (Train Fold Only)",
            )
        with cfg2:
            test_size = st.slider("Test Split Ratio (Stratified)", min_value=0.15, max_value=0.35, value=0.20, step=0.05)
        with cfg3:
            row_cap_label = st.selectbox(
                "Training Dataset Size Mode",
                options=["Full Dataset", "Stratified 50,000 Rows (Fast)"],
            )

        if st.button("Train All 4 Models & Evaluate", type="primary"):
            try:
                if data_source_choice.startswith("Use Local Kaggle Dataset"):
                    source_obj = DEFAULT_DATASET_PATH
                    source_label = str(DEFAULT_DATASET_PATH.name)
                elif data_source_choice.startswith("Use Saved Educational Sample"):
                    source_obj = edu_sample_path
                    source_label = "educational_sample.csv (Synthetic Benchmark)"
                else:
                    if uploaded_train_csv is None:
                        st.error("Please upload a labeled CSV file first.")
                        return
                    source_obj = uploaded_train_csv
                    source_label = uploaded_train_csv.name

                with st.spinner("Loading, validating, and cleaning dataset..."):
                    cleaned_df, clean_stats = load_csv_data(source_obj, require_target=True)
                    if row_cap_label.startswith("Stratified 50,000"):
                        cleaned_df = _stratified_subsample(cleaned_df, max_rows=50000)

                st.info(
                    f"Dataset ready: **{len(cleaned_df):,}** clean rows | "
                    f"Fraud cases: **{clean_stats['fraud_count']:,}** ({clean_stats['fraud_ratio']:.3%}) | "
                    f"Duplicates removed: **{clean_stats['duplicates_removed']:,}** | "
                    f"Missing feature values (imputed inside pipeline): **{clean_stats['missing_values_found']:,}**"
                )

                progress_bar = st.progress(0.0, text="Initializing training pipeline...")

                def _on_progress(model_name: str, idx: int, total: int):
                    progress_bar.progress((idx - 1) / total, text=f"Training {model_name} ({idx}/{total})...")

                metadata = train_and_evaluate_models(
                    df=cleaned_df,
                    imbalance_strategy=imbalance_strategy,
                    test_size=test_size,
                    dataset_source=source_label,
                    progress_callback=_on_progress,
                )
                progress_bar.progress(1.0, text="All 4 models trained and evaluated!")
                st.success(
                    f"Training complete! Best selected model: **{metadata['best_model_name']}** "
                    f"(Fraud Selection Score: {metadata['best_selection_score']:.4f})."
                )
            except DatasetValidationError as exc:
                st.error(f"Dataset Validation Error: {exc}")
            except Exception as exc:
                st.error(f"Training pipeline failed: {exc}")

    st.markdown("---")
    metadata = load_training_metadata()
    eval_path = MODELS_DIR / EVAL_ARTIFACTS_PATH.name
    model_df = get_latest_model_info()

    if metadata is None or not eval_path.exists() or model_df.empty:
        st.warning("No real model evaluation results exist yet. Train the 4 ML models above to view authentic metrics and diagnostic curves.")
        return

    eval_artifacts = joblib.load(eval_path)

    st.success(
        f"**Active Best Model:** `{metadata['best_model_name']}` | "
        f"**Dataset:** `{metadata['dataset_source']}` | "
        f"**Imbalance Strategy:** `{metadata['imbalance_strategy']}` | "
        f"**Train / Test Samples:** `{metadata['train_samples']:,}` / `{metadata['test_samples']:,}` | "
        f"**Trained At:** `{metadata['trained_at']} UTC`"
    )

    st.caption(
        f"Selection Policy: Best model is chosen via composite fraud score = "
        f"{MODEL_SELECTION_WEIGHTS['pr_auc']:.0%} PR-AUC + "
        f"{MODEL_SELECTION_WEIGHTS['recall']:.0%} Recall + "
        f"{MODEL_SELECTION_WEIGHTS['f1_score']:.0%} F1 Score — never Accuracy alone, "
        "because severe class imbalance makes accuracy misleading."
    )

    # Metrics Table
    display_cols = [
        "model_name",
        "is_best",
        "pr_auc",
        "recall_score",
        "precision_score",
        "f1_score",
        "roc_auc",
        "accuracy",
        "selection_score",
    ]
    table_df = model_df[display_cols].copy()
    table_df.columns = [
        "Model",
        "Selected Best",
        "PR-AUC",
        "Recall",
        "Precision",
        "F1 Score",
        "ROC-AUC",
        "Accuracy",
        "Composite Score",
    ]
    table_df["Selected Best"] = table_df["Selected Best"].map({1: "Yes", 0: "No"})
    st.dataframe(
        table_df.style.format(
            {
                "PR-AUC": "{:.4f}",
                "Recall": "{:.4f}",
                "Precision": "{:.4f}",
                "F1 Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "Accuracy": "{:.4f}",
                "Composite Score": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Comparison Chart
    st.plotly_chart(plot_model_comparison(model_df), use_container_width=True)

    # ROC & PR Curves
    c_roc, c_pr = st.columns(2)
    with c_roc:
        st.plotly_chart(plot_roc_curves(eval_artifacts), use_container_width=True)
    with c_pr:
        st.plotly_chart(plot_pr_curves(eval_artifacts), use_container_width=True)

    # Confusion Matrix selector
    st.markdown("### Confusion Matrix Inspection")
    cm_key = st.selectbox(
        "Select Model to View Confusion Matrix",
        options=list(eval_artifacts.keys()),
        format_func=lambda k: eval_artifacts[k]["model_name"],
    )
    selected_art = eval_artifacts[cm_key]
    st.plotly_chart(
        plot_confusion_matrix(selected_art["confusion_matrix"], selected_art["model_name"]),
        use_container_width=True,
    )
