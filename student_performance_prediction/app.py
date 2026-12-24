import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import dashboard
import ml

st.set_page_config(page_title="EduInsight", page_icon="🎓", layout="wide")
BLUE = "#2B4C9B"


@st.cache_resource(show_spinner="Training models...")
def get_model(df):
    return ml.train(df)


def chart(draw):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    draw(ax)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def safe_csv(df):
    # stop spreadsheet apps from running text cells as formulas
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
    return out.to_csv(index=False).encode()


st.sidebar.title("🎓 EduInsight")
page = st.sidebar.radio("Menu", ["Dashboard", "Predict a student", "Batch prediction", "Model and data"])
upload = st.sidebar.file_uploader("Your training data (CSV)", type="csv")

try:
    data = ml.clean(pd.read_csv(upload) if upload else ml.sample_data())
    model, name, table, (actual, predicted) = get_model(data)
except Exception as e:
    st.error(f"Could not use this file. {e}")
    st.stop()

if not upload:
    st.sidebar.info("Showing synthetic sample data. Upload real data for real results.")

data["predicted_score"] = ml.predict(model, data)
data["status"] = data.predicted_score.map(ml.risk)

if page == "Dashboard":
    dashboard.render(data, safe_csv)

elif page == "Predict a student":
    st.title("Predict a student's score")
    with st.form("student"):
        cols = st.columns(2)
        values = {k: cols[i % 2].slider(label, lo, hi, default)
                  for i, (k, (label, lo, hi, default)) in enumerate(ml.FEATURES.items())}
        go = st.form_submit_button("Predict score", type="primary")
    if go:
        score = ml.predict(model, pd.DataFrame([values]))[0]
        status = ml.risk(score)
        show = {"High risk": st.error, "Needs attention": st.warning, "On track": st.success}[status]
        show(f"Predicted final score: **{score} / 100**. Status: **{status}**.")
        st.subheader("Suggested actions")
        for tip in ml.advice(values):
            st.write("- " + tip)

elif page == "Batch prediction":
    st.title("Predict for a whole class")
    st.write("Upload a CSV with these columns: " + ", ".join(ml.FEATURES))
    st.download_button("Download template", safe_csv(ml.sample_data(10).drop(columns=ml.TARGET)),
                       "template.csv", "text/csv")
    batch = st.file_uploader("Class CSV", type="csv", key="batch")
    if batch:
        try:
            result = ml.clean(pd.read_csv(batch), need_target=False)
            result["predicted_score"] = ml.predict(model, result)
            result["status"] = result.predicted_score.map(ml.risk)
            st.caption("Blank or out-of-range values are filled with typical values. Check those rows.")
            st.dataframe(result, hide_index=True, width="stretch")
            st.download_button("Download results", safe_csv(result), "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Could not read this file. {e}")

else:
    st.title("Model and data")
    st.success(f"Model in use: {name} (lowest cross-validation error)")
    st.dataframe(table.round(2), hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("Actual and predicted scores")
        chart(lambda ax: (ax.scatter(actual, predicted, s=12, color=BLUE),
                          ax.plot([actual.min(), actual.max()], [actual.min(), actual.max()], "--", color="gray"),
                          ax.set_xlabel("Actual"), ax.set_ylabel("Predicted")))
    with right:
        st.subheader("Link with final score")
        corr = data[list(ml.FEATURES)].corrwith(data[ml.TARGET]).sort_values()
        chart(lambda ax: (ax.barh(corr.index, corr.values, color=BLUE), ax.set_xlabel("Correlation")))
    st.caption("Correlation shows association, not cause. Predictions support teachers and do not replace their judgement.")