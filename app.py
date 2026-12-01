from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from rankiit.pipeline import load_checkpoint, predict_next_questions
from rankiit.data import SKILL_NAMES

st.set_page_config(page_title="RankIIT | Cognitive Engine", page_icon="🧠", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.7rem; padding-bottom: 2.5rem; max-width: 1250px;}
.hero {padding: 1.35rem 1.5rem; border: 1px solid rgba(120,130,150,.24); border-radius: 18px; background: linear-gradient(115deg, rgba(66,133,244,.12), rgba(120,80,210,.08));}
.hero h1 {font-size: 2.2rem; margin: 0; letter-spacing: -.04em;}
.hero p {margin: .45rem 0 0 0; color: #98a2b3; font-size: 1rem;}
.small-muted {color: #98a2b3; font-size: .85rem;}
div[data-testid="stMetric"] {border: 1px solid rgba(120,130,150,.22); padding: .8rem; border-radius: 14px;}
</style>
<div class="hero">
  <h1>🧠 RankIIT Cognitive Engine</h1>
  <p>Query-aware knowledge tracing · Student-state estimation · Adaptive practice prototype</p>
</div>
""", unsafe_allow_html=True)

checkpoint = ROOT / "artifacts" / "rankiit_cognitive_engine.pt"
if not checkpoint.exists():
    st.error("Model checkpoint not found. Run `python scripts/train.py` from the project root first.")
    st.stop()
model, metadata = load_checkpoint(checkpoint)

with st.sidebar:
    st.markdown("### Learner session")
    st.caption("Create a sequence of past interactions. The model estimates next-question correctness by concept.")
    if "history" not in st.session_state:
        st.session_state.history = [
            {"skill_id": 0, "correct": 1, "difficulty": 0.35},
            {"skill_id": 1, "correct": 0, "difficulty": 0.70},
            {"skill_id": 2, "correct": 1, "difficulty": 0.45},
            {"skill_id": 3, "correct": 0, "difficulty": 0.80},
            {"skill_id": 1, "correct": 1, "difficulty": 0.55},
            {"skill_id": 4, "correct": 1, "difficulty": 0.35},
        ]
    skill_label = st.selectbox("Concept attempted", SKILL_NAMES)
    outcome = st.radio("Outcome", ["Correct", "Incorrect"], horizontal=True)
    difficulty = st.slider("Question difficulty", 0.0, 1.0, 0.5, 0.05)
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Add attempt", use_container_width=True):
            st.session_state.history.append({"skill_id": SKILL_NAMES.index(skill_label),
                                             "correct": int(outcome == "Correct"),
                                             "difficulty": float(difficulty)})
    with col_b:
        if st.button("Reset", use_container_width=True):
            st.session_state.history = []
    st.caption(f"{len(st.session_state.history)} recorded interactions")
    if st.session_state.history and st.button("Undo last", use_container_width=True):
        st.session_state.history.pop()

history = st.session_state.history
if not history:
    st.info("Add at least one attempt to generate predictions.")
    st.stop()

predictions = predict_next_questions(model, history, difficulty=difficulty, skill_names=SKILL_NAMES)
frame = pd.DataFrame(predictions)
frame["predicted_correctness_pct"] = 100 * frame["predicted_correctness"]

col1, col2, col3, col4 = st.columns(4)
with col1: st.metric("Interactions", len(history))
with col2: st.metric("Concepts attempted", len({x["skill_id"] for x in history}))
with col3: st.metric("Observed accuracy", f"{100 * sum(x['correct'] for x in history) / len(history):.0f}%")
with col4: st.metric("Query difficulty", f"{difficulty:.2f}")

left, right = st.columns([1.3, 1])
with left:
    st.markdown("### Predicted next-question success")
    st.caption("Lower predicted correctness can indicate a useful practice opportunity—not a diagnosis of mastery.")
    chart = px.bar(frame.sort_values("predicted_correctness_pct"), x="predicted_correctness_pct", y="skill",
                   orientation="h", range_x=[0, 100], text=frame.sort_values("predicted_correctness_pct")["predicted_correctness_pct"].map(lambda x:f"{x:.1f}%"))
    chart.update_layout(height=420, margin=dict(l=0,r=15,t=15,b=10), xaxis_title="Predicted probability (%)",
                        yaxis_title="", showlegend=False)
    st.plotly_chart(chart, use_container_width=True)
with right:
    st.markdown("### Suggested practice order")
    for rank, row in enumerate(predictions[:5], start=1):
        st.markdown(f"**{rank}. {row['skill']}**  ")
        st.progress(float(row["predicted_correctness"]))
        st.caption(f"Predicted correctness: {row['predicted_correctness']:.1%}")
    st.markdown("---")
    st.markdown("### Recent interaction history")
    hist_df = pd.DataFrame([{"Concept": SKILL_NAMES[x["skill_id"]],
                             "Result": "Correct" if x["correct"] else "Incorrect",
                             "Difficulty": x["difficulty"]} for x in history[-12:]])
    st.dataframe(hist_df, hide_index=True, use_container_width=True)

st.markdown("---")
st.markdown("### Model provenance & limitations")
st.info("This demo runs a locally loaded PyTorch checkpoint. It was trained on synthetic learner sequences generated by this repository. It has not been validated on real JEE/student records; outputs are predicted correctness probabilities, not validated mastery scores or high-stakes recommendations.")
with st.expander("Technical details"):
    st.json({"model": metadata.get("model"), "training_data": metadata.get("data"),
             "seed": metadata.get("seed"), "trained_students": metadata.get("students"),
             "sequence_length": metadata.get("sequence_length"), "skills": metadata.get("skills")})
    st.download_button("Download current learner history (JSON)",
                       data=pd.Series(history).to_json(orient="values", indent=2),
                       file_name="rankiit_demo_history.json", mime="application/json")
