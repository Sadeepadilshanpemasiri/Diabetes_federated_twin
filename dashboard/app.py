"""Local Streamlit interface for the diabetes digital twin prototype."""

import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src.evaluation import PROJECT_ROOT
from src.explainability import GLOBAL_ROWS, PRIMARY_SEED, DiabetesExplainer, load_background
from src.federated_model import federated_checkpoint_name
from src.prepare_grouped_split import DEFAULT_EXPERIMENT


LABELS = {
    "Age": "Age group",
    "BMI": "BMI",
    "GenHlth": "General health",
    "HighBP": "High blood pressure",
    "HighChol": "High cholesterol",
    "PhysActivity": "Physical activity",
    "CholCheck": "Cholesterol check in the past 5 years",
    "Smoker": "Smoked at least 100 cigarettes in lifetime",
    "Stroke": "History of stroke",
    "HeartDiseaseorAttack": "History of heart disease or attack",
    "Fruits": "Fruit at least once a day",
    "Veggies": "Vegetables at least once a day",
    "HvyAlcoholConsump": "Heavy alcohol consumption",
    "AnyHealthcare": "Health coverage",
    "NoDocbcCost": "Could not see a doctor due to cost",
    "MentHlth": "Poor mental health days in the past 30 days",
    "PhysHlth": "Poor physical health days in the past 30 days",
    "DiffWalk": "Difficulty walking or climbing stairs",
    "Sex": "Sex (survey category)",
    "Education": "Education level",
    "Income": "Annual household income (USD)",
}
OPTIONS = {
    "Age": dict(enumerate(["18–24", "25–29", "30–34", "35–39", "40–44", "45–49",
                           "50–54", "55–59", "60–64", "65–69", "70–74", "75–79", "80+"], 1)),
    "GenHlth": dict(enumerate(["Excellent", "Very good", "Good", "Fair", "Poor"], 1)),
    "Sex": {0: "Female", 1: "Male"},
    "Education": dict(enumerate(["No school or kindergarten", "Grades 1–5", "Grades 6–11",
                                 "High school graduate", "Some college or technical school",
                                 "College graduate"], 1)),
    "Income": dict(enumerate(["Under $10,000", "$10,000–14,999", "$15,000–19,999",
                              "$20,000–24,999", "$25,000–34,999", "$35,000–49,999",
                              "$50,000–74,999", "$75,000 or more"], 1)),
}
RANGES = {"BMI": (12, 98), "MentHlth": (0, 30), "PhysHlth": (0, 30)}
DEFAULT_PROFILE = {
    "Age": 7, "BMI": 29, "GenHlth": 3, "HighBP": 0, "HighChol": 0, "PhysActivity": 1,
    "CholCheck": 1, "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
    "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1,
    "NoDocbcCost": 0, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0,
    "Sex": 0, "Education": 6, "Income": 6,
}
HISTORY_DB = Path(os.environ.get("DIABETES_TWIN_HISTORY_DB", PROJECT_ROOT / "results/profile_history.sqlite3"))
EXPERIMENT_DIR = DEFAULT_EXPERIMENT
CHECKPOINT = EXPERIMENT_DIR / "models" / federated_checkpoint_name("iid", PRIMARY_SEED)
SCALER = EXPERIMENT_DIR / "models" / "scaler.joblib"
GLOBAL_IMPORTANCE = EXPERIMENT_DIR / "results" / "shap" / "global_importance.csv"


def connect_history():
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(HISTORY_DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("""
        CREATE TABLE IF NOT EXISTS profile_updates (
            id INTEGER PRIMARY KEY,
            profile_id TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            inputs TEXT NOT NULL,
            score REAL NOT NULL
        )
    """)
    return db


def load_history(profile_id):
    with closing(connect_history()) as db:
        rows = db.execute(
            "SELECT recorded_at, inputs, score FROM profile_updates WHERE profile_id = ? ORDER BY id",
            (profile_id,),
        ).fetchall()
    return [(row["recorded_at"], json.loads(row["inputs"]), row["score"]) for row in rows]


def save_profile(profile_id, profile, score):
    inputs = json.dumps(profile, sort_keys=True)
    with closing(connect_history()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        last = db.execute(
            "SELECT inputs FROM profile_updates WHERE profile_id = ? ORDER BY id DESC LIMIT 1",
            (profile_id,),
        ).fetchone()
        if last is not None and last["inputs"] == inputs:
            return False
        db.execute(
            "INSERT INTO profile_updates (profile_id, recorded_at, inputs, score) VALUES (?, ?, ?, ?)",
            (profile_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), inputs, score),
        )
    return True


def explain_profile(profile):
    if "profile_explainer" not in st.session_state:
        background = load_background(EXPERIMENT_DIR)
        scaler = joblib.load(SCALER)
        st.session_state.profile_explainer = DiabetesExplainer(CHECKPOINT, scaler, background)

    cached = st.session_state.get("latest_explanation")
    if cached is None or cached[0] != profile:
        scores, explanation = st.session_state.profile_explainer.explain(pd.DataFrame([profile]))
        cached = (profile.copy(), float(scores[0]), explanation)
        st.session_state.latest_explanation = cached
    return cached[1], cached[2]


def feature_input(key, current, column):
    label = LABELS[key]
    widget_key = f"feature_{key}"
    if key in OPTIONS:
        choices = OPTIONS[key]
        return column.selectbox(label, list(choices), index=list(choices).index(current),
                                format_func=choices.__getitem__, key=widget_key)
    if key in RANGES:
        minimum, maximum = RANGES[key]
        return column.number_input(label, minimum, maximum, int(current), step=1, key=widget_key)
    return int(column.toggle(label, bool(current), key=widget_key, wrap=True))


def profile_form(current):
    with st.form("profile"):
        columns = st.columns(2)
        keys = list(LABELS)
        values = {key: feature_input(key, current[key], columns[i % 2])
                  for i, key in enumerate(keys[:6])}
        with st.expander("Additional survey inputs"):
            extra = st.columns(2)
            values.update({key: feature_input(key, current[key], extra[i % 2])
                           for i, key in enumerate(keys[6:])})
        submitted = st.form_submit_button("Update prediction", type="primary", width="stretch")
    return submitted, values


def ranked_contributions(explanation):
    rows = pd.DataFrame({
        "Feature": [LABELS[key] for key in explanation.feature_names],
        "Contribution": explanation.values[0],
    })
    rows["Magnitude"] = rows["Contribution"].abs()
    return rows.nlargest(9, "Magnitude")


def show_contributions(rows):
    chart = alt.Chart(rows).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Feature:N", sort=rows["Feature"].tolist(), title=None,
                axis=alt.Axis(labelLimit=220)),
        x=alt.X("Contribution:Q", title="SHAP contribution (logit units)"),
        color=alt.condition(alt.datum.Contribution >= 0, alt.value("#167971"), alt.value("#bd5545")),
        tooltip=["Feature", alt.Tooltip("Contribution:Q", format="+.3f")],
    ).properties(height=270)
    st.altair_chart(chart, width="stretch")
    st.caption("Teal bars raise the model output relative to its reference. Red bars lower it.")


def display_value(key, value):
    if key in RANGES:
        return str(value)
    return OPTIONS.get(key, {0: "No", 1: "Yes"})[value]


def profile_edits(before, after):
    return [
        f"{label}: {display_value(key, before[key])} → {display_value(key, after[key])}"
        for key, label in LABELS.items()
        if before[key] != after[key]
    ]


def saved_time(timestamp):
    return pd.Timestamp(timestamp).tz_convert("Asia/Colombo").strftime("%d %b %Y, %H:%M:%S")


def show_summary(history, score, contributions):
    timestamp, profile, _ = history[-1]
    previous = history[-2] if len(history) > 1 else None

    st.subheader("Profile review summary")
    st.caption(f"Latest saved profile · {saved_time(timestamp)} (Sri Lanka time)")
    st.text(f"Age group {display_value('Age', profile['Age'])}  ·  BMI {profile['BMI']}  ·  "
            f"General health: {display_value('GenHlth', profile['GenHlth'])}")

    estimate, changes, drivers = st.columns([1, 1.15, 1.35], gap="medium")
    with estimate:
        delta = f"{(score - previous[2]) * 100:+.2f} pp" if previous else None
        st.metric("Diabetes-status model score", f"{score:.2%}", delta=delta, delta_color="off")
        if previous:
            st.caption(f"Previous score {previous[2]:.2%} · pp = percentage points")
        else:
            st.caption("Starting profile")

    with changes:
        st.markdown("**Latest profile edits**")
        if previous:
            edits = ["- " + edit.replace("$", r"\$") for edit in profile_edits(previous[1], profile)]
            st.markdown("\n".join(edits[:3]))
            if len(edits) > 3:
                with st.expander(f"Show {len(edits) - 3} more edits"):
                    st.markdown("\n".join(edits[3:]))
        else:
            st.caption("Profile edits will appear after the first update.")

    with drivers:
        st.markdown("**Top factors in this score**")
        factors = contributions[contributions["Magnitude"] > 0].head(3)
        for feature, contribution, _ in factors.itertuples(index=False, name=None):
            direction = "Raises" if contribution > 0 else "Lowers"
            st.markdown(f"- **{feature}** · {direction}")
        st.caption("SHAP shows model associations relative to a training reference sample.")

    st.caption("Research estimate for the survey label (prediabetes or diabetes), using synthetic inputs. "
               "Diagnosis and treatment require clinical assessment.")


def show_history(history):
    records = []
    for index, (timestamp, profile, score) in enumerate(history):
        previous = history[index - 1] if index else None
        changes = profile_edits(previous[1], profile) if previous else []
        records.append({
            "Update": index + 1,
            "Saved at": saved_time(timestamp),
            "Model score": score,
            "Change": f"{(score - previous[2]) * 100:+.2f} pp" if previous else "—",
            "Profile edits": ", ".join(changes) or "Starting profile",
        })

    st.subheader("Profile update history")
    st.caption("Saved on this computer. Times are shown in Sri Lanka time.")
    table = pd.DataFrame(records)
    if len(table) > 1:
        chart = alt.Chart(table).mark_line(point=True, color="#167971").encode(
            x=alt.X("Update:Q", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("Model score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            tooltip=["Update", alt.Tooltip("Model score:Q", format=".2%"), "Profile edits"],
        ).properties(height=220)
        st.altair_chart(chart, width="stretch")
    # Allow horizontal scrolling past the longest edit, including cell padding.
    edits_width = max(400, 10 * max(table["Profile edits"].str.len(), default=0) + 32)
    st.dataframe(table.iloc[::-1], hide_index=True, width="stretch", column_config={
        "Update": st.column_config.NumberColumn(width="small", pinned=True),
        "Model score": st.column_config.NumberColumn(format="percent"),
        "Profile edits": st.column_config.TextColumn(width=edits_width),
    })


def show_global_importance():
    st.subheader("Global feature importance")
    st.caption(f"Average absolute SHAP contribution across {GLOBAL_ROWS} grouped test records for IID FedAvg, seed {PRIMARY_SEED}.")
    data = pd.read_csv(GLOBAL_IMPORTANCE)
    data = data.nlargest(10, f"Seed {PRIMARY_SEED}").rename(columns={f"Seed {PRIMARY_SEED}": "Importance"})
    data["Feature"] = data["Feature"].map(LABELS)
    chart = alt.Chart(data).mark_bar(color="#167971", cornerRadiusEnd=4).encode(
        y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250)),
        x=alt.X("Importance:Q", title="Mean absolute SHAP contribution (logit units)"),
        tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")],
    ).properties(height=330)
    st.altair_chart(chart, width="stretch")


def main():
    st.set_page_config(page_title="Diabetes Digital Twin", page_icon="📊", layout="wide")
    st.html("""
        <style>
        .stMainBlockContainer { max-width: 1320px; padding-top: 2.5rem; }
        .twin-banner { padding: 1.6rem 2rem; border-radius: 1rem; color: #fff;
                       background: linear-gradient(112deg,#133833,#1c594f); margin-bottom: 1.35rem; }
        .twin-banner h1 { color: #fff; font-size: clamp(1.6rem,3vw,2.65rem); margin: 0; padding: 0; }
        .twin-banner p { color: #d8ebe6; margin: .55rem 0 0; }
        </style>
        <section class="twin-banner">
          <h1>Diabetes Digital Twin</h1>
          <p>Research prototype for reviewing diabetes-status model estimates.</p>
        </section>
    """)

    assets = (CHECKPOINT, SCALER, GLOBAL_IMPORTANCE, EXPERIMENT_DIR / "data" / "processed" / "train.csv")
    if any(not path.is_file() for path in assets):
        st.error("The grouped experiment needs its training data, model, scaler and SHAP results before the dashboard can start.")
        return

    profile_id = st.query_params.get("profile", "")
    if not re.fullmatch(r"[0-9a-f]{32}", profile_id):
        profile_id = uuid4().hex
        st.query_params["profile"] = profile_id
    profile_id = f"grouped-iid-{PRIMARY_SEED}:{profile_id}"
    history = load_history(profile_id)
    if not history:
        score, _ = explain_profile(DEFAULT_PROFILE)
        save_profile(profile_id, DEFAULT_PROFILE, score)
        history = load_history(profile_id)

    overview, history_tab, global_tab = st.tabs(["Profile & prediction", "Update history", "Global importance"])
    with overview:
        summary = st.container(border=True)
        left, right = st.columns([1, 1.1], gap="medium")
        with left, st.container(border=True):
            st.subheader("Edit survey profile")
            st.caption("Use synthetic values. Select Update prediction to save edits and refresh the summary.")
            submitted, profile = profile_form(history[-1][1])
            if submitted:
                score, _ = explain_profile(profile)
                saved = save_profile(profile_id, profile, score)
                history = load_history(profile_id)
                if saved:
                    st.success("Prediction updated and saved to history.")
                else:
                    st.info("Change a profile value to save a new update.")
        score, explanation = explain_profile(history[-1][1])
        contributions = ranked_contributions(explanation)
        with summary:
            show_summary(history, score, contributions)
        with right, st.container(border=True):
            st.subheader("Feature contributions")
            st.caption(f"Grouped split · IID FedAvg · Seed {PRIMARY_SEED}")
            show_contributions(contributions)
    with history_tab:
        show_history(history)
    with global_tab:
        show_global_importance()


if __name__ == "__main__":
    main()
