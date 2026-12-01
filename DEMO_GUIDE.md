# Recruiter Demo Guide (3–4 minutes)

## 1. Start with the task (20 seconds)

"RankIIT Cognitive Engine is a compact knowledge-tracing prototype. Given a learner's previous concept-level attempts and a candidate question's concept and difficulty, it estimates the probability that the learner will answer that next question correctly. It is not an LLM or a chatbot; it is a task-specific sequence model."

## 2. Show the architecture (30 seconds)

Open `docs/architecture.svg` or the architecture section in `README.md`.

Walk through:

1. Past events are encoded from concept, answer, and difficulty.
2. A two-layer GRU models temporal interaction history.
3. The next question's concept and difficulty form a query.
4. Causal attention retrieves relevant historical states.
5. A prediction head returns next-item correctness probability.

## 3. Show that training is real and reproducible (45 seconds)

Run:

```bash
python scripts/train.py --students 3000 --sequence-length 44 --epochs 18 --seed 42
```

Then show `artifacts/training_history.csv`, `artifacts/rankiit_cognitive_engine.pt`, and `artifacts/evaluation_report.json`. Explain that the included checkpoint was trained on the synthetic simulator and that the model has 79,621 trainable parameters.

## 4. Show the benchmark (40 seconds)

Open `artifacts/evaluation_report.json` for the fixed-seed test metrics and `artifacts/multi_seed_summary.json` for the three-seed check. Explain why the split is by whole learner and why the baseline is a Beta-smoothed historical per-concept success rate.

Do not describe these numbers as real JEE or production performance: both comparisons use the same synthetic simulator.

## 5. Run the interactive app (60 seconds)

```bash
streamlit run app.py
```

Add a few correct and incorrect attempts for different concepts. Vary difficulty and show how the next-question predictions and practice ordering change.

## 6. Close with limitations (20 seconds)

"This is an experimental prototype, not a validated educational product. The current evidence is synthetic. My next step is benchmarking against a licensed public knowledge-tracing dataset, adding BKT/IRT baselines, and then validating on consented, anonymized RankIIT interactions."

## Questions you should be ready to answer

**Why a GRU?** It is a compact way to model ordered learner interactions and state changes without requiring a large transformer.

**Why attention?** The next item's concept and difficulty can query the history, allowing relevant past interactions to contribute more to the prediction.

**How do you avoid leakage?** The target is the next event; model inputs stop at the previous event. A causal mask prevents future sequence positions from influencing earlier predictions. Whole learners are kept in a single data split.

**What does the probability mean?** It is the model's estimate of next-item correctness under the synthetic training distribution. It is not a validated mastery score.

**What is original here?** The repository contains an independent implementation of the synthetic learner simulator, event encoding, query-aware GRU/attention model, training/evaluation pipeline, baseline, diagnostics, tests, and demo. It is grounded in established knowledge-tracing research; it does not claim a new foundation-model architecture.
