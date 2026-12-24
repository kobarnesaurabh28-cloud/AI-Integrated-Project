import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import ml

NAVY, BLUE, GRID = "#17213A", "#2B4C9B", "#E3E9F4"
COLORS = {"High risk": "#C2413B", "Needs attention": "#D99A1E", "On track": "#23856D"}


def draw(title, plot):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        fig, ax = plt.subplots(figsize=(6, 3.2))
        plot(ax)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, colors=NAVY)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def donut(ax, d):
    n = d.status.value_counts().reindex(COLORS, fill_value=0)
    ax.pie(n, colors=list(COLORS.values()), startangle=90, wedgeprops={"width": 0.32, "edgecolor": "white"})
    ax.text(0, 0, f"{len(d)}\nstudents", ha="center", va="center", fontsize=13, color=NAVY)
    ax.legend([f"{k}: {v}" for k, v in n.items()], loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)


def histogram(ax, d):
    ax.hist(d.predicted_score, bins=np.arange(0, 105, 5), color=BLUE, edgecolor="white")
    ax.set_xlabel("Predicted score")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)


def compare(ax, d):
    keys = ["attendance", "previous_marks", "assignment_score"]
    x = np.arange(len(keys))
    for i, (status, color) in enumerate(COLORS.items()):
        ax.bar(x + (i - 1) * 0.26, d[d.status == status][keys].mean(), 0.26, color=color, label=status)
    ax.set_xticks(x, ["Attendance", "Previous marks", "Assignments"])
    ax.set_ylim(0, 125)
    ax.legend(frameon=False, ncol=3, fontsize=8)


def trend(ax, d):
    band = np.minimum((d.study_hours // 2).astype(int) * 2, 10)
    g = d.groupby(band).predicted_score.mean()
    ax.plot(g.index + 1, g.values, marker="o", color=BLUE, linewidth=2.5)
    ax.set_xlabel("Study hours per day")
    ax.set_ylabel("Average predicted score")
    ax.grid(axis="y", color=GRID)


def table(d, safe_csv):
    st.dataframe(d, hide_index=True, width="stretch", column_config={
        "predicted_score": st.column_config.ProgressColumn("Predicted score", min_value=0, max_value=100, format="%.1f"),
        "attendance": st.column_config.NumberColumn("Attendance", format="%.1f%%"),
    })
    st.download_button("Download this list", safe_csv(d), "students.csv", "text/csv")


def render(data, safe_csv):
    st.markdown(f"""<div style="background:{NAVY};color:white;padding:22px 26px;border-radius:12px;margin-bottom:16px">
<div style="font-size:28px;font-weight:700">Student performance dashboard</div>
<div style="opacity:.8">See who is on track and who needs support</div></div>""", unsafe_allow_html=True)

    f1, f2 = st.columns([2, 1])
    picked = f1.multiselect("Status", list(COLORS), default=list(COLORS))
    low, high = f2.slider("Attendance range (%)", 0, 100, (0, 100))
    keep = data.status.isin(picked) & (data.attendance.isna() | data.attendance.between(low, high))
    d = data[keep]
    if d.empty:
        st.info("No students match these filters. Widen the status or attendance range.")
        return

    risk = d.status == "High risk"
    cards = st.columns(4)
    cards[0].metric("Students shown", f"{len(d):,}", f"of {len(data):,}", delta_color="off", border=True)
    cards[1].metric("Average predicted score", f"{d.predicted_score.mean():.1f}", border=True)
    cards[2].metric("Pass rate (50 and above)", f"{(~risk).mean():.0%}", border=True)
    cards[3].metric("High-risk students", int(risk.sum()), border=True)

    overview, support, profile = st.tabs(["Overview", "Students needing support", "Student profile"])
    with overview:
        a, b = st.columns(2)
        with a:
            draw("Status split", lambda ax: donut(ax, d))
            draw("Averages by status", lambda ax: compare(ax, d))
        with b:
            draw("Score distribution", lambda ax: histogram(ax, d))
            draw("Study time and score", lambda ax: trend(ax, d))
    with support:
        watch = d[d.status != "On track"].sort_values("predicted_score")
        if watch.empty:
            st.success("No students in this selection need support.")
        else:
            table(watch, safe_csv)
    with profile:
        ids = list(d.student_id if "student_id" in d else d.index + 1)
        i = st.selectbox("Choose a student", range(len(d)), format_func=lambda n: str(ids[n]))
        row = d.iloc[i]
        x, y = st.columns(2)
        x.metric("Predicted score", f"{row.predicted_score:.1f}", border=True)
        y.metric("Status", row.status, border=True)
        for key, (label, _, top, _) in ml.FEATURES.items():
            value = row[key]
            if value == value:
                st.progress(min(value / top, 1.0), text=f"{label}: {value:g}")
        st.markdown("**Suggested actions**")
        for tip in ml.advice(row):
            st.write("- " + tip)