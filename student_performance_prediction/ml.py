import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

# column: (label, min, max, default)
FEATURES = {
    "study_hours": ("Study hours per day", 0.0, 12.0, 4.0),
    "attendance": ("Attendance (%)", 0.0, 100.0, 75.0),
    "previous_marks": ("Previous marks (%)", 0.0, 100.0, 65.0),
    "assignment_score": ("Assignment score (%)", 0.0, 100.0, 70.0),
    "sleep_hours": ("Sleep hours per day", 3.0, 12.0, 7.0),
}
TARGET = "final_score"


def sample_data(n=800, seed=42):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "student_id": [f"S{i:04d}" for i in range(1, n + 1)],
        "study_hours": r.normal(4, 1.8, n),
        "attendance": r.normal(76, 13, n),
        "previous_marks": r.normal(64, 14, n),
        "assignment_score": r.normal(70, 13, n),
        "sleep_hours": r.normal(7, 1.1, n),
    })
    for c, (_, lo, hi, _) in FEATURES.items():
        d[c] = d[c].clip(lo, hi).round(1)
    d[TARGET] = (2.6 * d.study_hours + 0.18 * d.attendance + 0.38 * d.previous_marks
                 + 0.17 * d.assignment_score + 0.8 * d.sleep_hours - 1
                 + r.normal(0, 4, n)).clip(0, 100).round(1)
    return d


def clean(df, need_target=True):
    d = df.copy()
    d.columns = d.columns.str.strip().str.lower().str.replace(" ", "_")
    cols = list(FEATURES) + ([TARGET] if need_target else [])
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    d = d.drop_duplicates()
    for c in cols:
        lo, hi = FEATURES[c][1:3] if c in FEATURES else (0, 100)
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].where(d[c].between(lo, hi))
    if need_target:
        d = d.dropna(subset=[TARGET])
        if len(d) < 30:
            raise ValueError("Training needs at least 30 valid rows.")
    return d.reset_index(drop=True)


def train(df):
    X, y = df[list(FEATURES)], df[TARGET]
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    rows, fitted = [], {}
    for name, m in models.items():
        p = make_pipeline(SimpleImputer(strategy="median"), m)
        cv = -cross_val_score(p, Xa, ya, cv=5, scoring="neg_mean_absolute_error").mean()
        fitted[name] = p.fit(Xa, ya)
        pred = p.predict(Xb)
        rows.append({"Model": name, "CV error (marks)": cv,
                     "Test error (marks)": mean_absolute_error(yb, pred), "R2": r2_score(yb, pred)})
    table = pd.DataFrame(rows).sort_values("CV error (marks)")
    name = table.iloc[0]["Model"]
    return fitted[name], name, table, (yb, fitted[name].predict(Xb))


def predict(model, df):
    return np.clip(model.predict(df[list(FEATURES)]), 0, 100).round(1)


def risk(score):
    return "High risk" if score < 50 else "Needs attention" if score < 65 else "On track"


def advice(row):
    tips = []
    if row["attendance"] < 75:
        tips.append("Attendance is below 75%. Agree on an attendance plan.")
    if row["study_hours"] < 3:
        tips.append("Study time is under 3 hours a day. Set a fixed timetable.")
    if row["assignment_score"] < 60:
        tips.append("Assignment scores are low. Offer help and track submissions.")
    if row["previous_marks"] < 55:
        tips.append("Previous marks are weak. Revise the basics with a mentor.")
    if row["sleep_hours"] < 6:
        tips.append("Sleep is under 6 hours. Discuss a healthier routine.")
    return tips or ["No major concern in these factors. Keep up the current routine."]
