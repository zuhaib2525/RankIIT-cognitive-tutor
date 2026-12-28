# RankIIT Cognitive Engine

**A research-style, query-aware knowledge-tracing prototype for adaptive JEE practice.**

The model has **79,621 trainable parameters** and is implemented and trained in PyTorch. For a guided walkthrough, see [`DEMO_GUIDE.md`](DEMO_GUIDE.md).

RankIIT Cognitive Engine predicts a learner's probability of answering a *next question* correctly, conditioned on their prior concept-level interaction history and the next question's concept and difficulty. It combines a recurrent interaction encoder with causal attention over the learner's history and a query-conditioned prediction head.

> **Evidence boundary:** the included training run uses a deterministic synthetic learner simulator. It does not use real student records, official JEE data, or a public benchmark. The reported metrics are only evidence that this code trains and evaluates on the simulator. They are not evidence of real-world JEE accuracy, validated mastery estimation, or learning gains.

<p align="center">
  <img src="docs/architecture.svg" alt="RankIIT Cognitive Engine architecture" width="920" />
</p>

## Why this is more than a chatbot

- **Temporal modelling:** a GRU encodes the ordered sequence of concepts, outcomes, and question difficulties.
- **Question-aware prediction:** the upcoming concept and difficulty query the encoded history through causal attention.
- **Learner-level holdout:** train, validation, and test partitions are split by whole simulated learner, not by individual events.
- **Benchmarked evaluation:** the model is compared with a Beta-smoothed per-learner/per-concept historical-accuracy baseline.
- **Calibration diagnostics:** ROC-AUC, accuracy, Brier score, log loss, and 10-bin expected calibration error are reported.
- **Inspectable demo:** a Streamlit app lets a reviewer enter a learner's interaction history and inspect next-question predictions.

## Current reproducible experiment

The checked-in checkpoint and report were produced with seed `42`, 3,000 simulated learners, 44 interactions per learner, and a 70/15/15 split by learner. The held-out test set contains 19,350 next-question predictions.

| Metric | Query-aware model | Historical baseline |
|---|---:|---:|
| ROC-AUC ↑ | **0.6432** | 0.6007 |
| Accuracy ↑ | **0.6452** | 0.6332 |
| Brier score ↓ | **0.2201** | 0.2274 |
| Log loss ↓ | **0.6305** | 0.6464 |
| ECE, 10 bins ↓ | **0.0083** | 0.0258 |

These results are from one seed and one synthetic data-generating process. They are not a statistical claim of superiority on external data.

A smaller **three-seed robustness check** (1,400 learners per seed, 30 interactions each, 8 epochs; seeds 13, 42, and 2026) was also run. Mean ROC-AUC was **0.6299 ± 0.0077** for the model and **0.5965 ± 0.0074** for the historical baseline. Mean Brier score was **0.2249 ± 0.0033** and **0.2297 ± 0.0021**, respectively. This is still a check on the same synthetic simulator, not an external-data validation. Full per-seed values are in `artifacts/multi_seed_summary.json`.

![Training curves](artifacts/training_curves.png)

![Metric comparison](artifacts/metric_comparison.png)

## Architecture

```mermaid
flowchart TD
    A[Past interaction sequence\nconcept · answer · difficulty] --> B[Feature embeddings]
    B --> C[Event projection]
    C --> D[2-layer GRU]
    D --> E[Causal history attention]
    F[Next question\nconcept + difficulty] --> G[Query embedding]
    G --> E
    E --> H[Query-conditioned prediction head]
    H --> I[Probability of next answer being correct]
    I --> J[Practice sequencing prototype]
```

At prediction step `t`, the attention mask only allows history states at positions `≤ t`. The model is trained to predict interaction `t+1` from interactions up through `t`; the target answer is never part of the input.

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

### 2. Reproduce the training run

```bash
python scripts/train.py --students 3000 --sequence-length 44 --epochs 18 --seed 42
```

Optional multi-seed check (takes longer):

```bash
python scripts/benchmark_seeds.py
```

The script chooses CUDA when available and otherwise uses CPU. It writes the model checkpoint, training history, concept diagnostics, and evaluation report to `artifacts/`.

### 3. Launch the interactive demo

```bash
streamlit run app.py
```

The app loads `artifacts/rankiit_cognitive_engine.pt`. The sidebar lets you add correct and incorrect attempts and vary question difficulty. Predictions are recomputed for each concept.

### 4. Run automated tests

```bash
pytest -q
```

One of the tests rebuilds the held-out learners, scores the checked-in model and the baseline on them, and compares every metric with `artifacts/evaluation_report.json`. GitHub runs the suite on each push and pull request.

### 5. Explore the notebook

Open [`notebooks/RankIIT_Cognitive_Engine.ipynb`](notebooks/RankIIT_Cognitive_Engine.ipynb). It walks through data generation, model construction, training, baseline comparison, calibration, and inference.

## Repository layout

```text
rankiit-cognitive-engine/
├── app.py                         # interactive Streamlit demonstration
├── DEMO_GUIDE.md                  # recruiter walkthrough and interview Q&A
├── src/rankiit/
│   ├── data.py                     # synthetic learner simulator + student split
│   ├── model.py                    # GRU + causal attention model
│   ├── metrics.py                  # discrimination, error and calibration metrics
│   └── pipeline.py                 # loaders, trainer, evaluation, checkpointing
├── scripts/train.py                # reproducible end-to-end training entrypoint
├── scripts/benchmark_seeds.py      # three-seed robustness check
├── scripts/make_plots.py           # regenerate result figures
├── notebooks/RankIIT_Cognitive_Engine.ipynb
├── tests/test_pipeline.py          # reproducibility, leakage, shape, save/load, published results
├── CITATION.cff
├── pyproject.toml
├── artifacts/
│   ├── rankiit_cognitive_engine.pt
│   ├── evaluation_report.json
│   ├── training_history.csv
│   ├── concept_diagnostics.json
│   ├── multi_seed_summary.json
│   ├── multi_seed_robustness.png
│   ├── training_curves.png
│   └── metric_comparison.png
└── docs/
    ├── architecture.md
    ├── model-card.md
    └── architecture.svg
```

## Model design

### Historical event encoder
Each past event is represented by a concept ID, binary response, and normalized item difficulty. Learned embeddings and a small projection network produce event vectors that are passed through a two-layer GRU.

### Query-aware causal attention
The next question's concept and difficulty form a query. The query attends over the GRU history states, with a triangular causal mask. This lets the model focus on relevant past attempts without observing future events.

### Prediction head
A feed-forward head combines the current recurrent state, attention context, projected query, and concept embedding to estimate next-answer correctness.

### Objective
Binary cross-entropy on the next interaction's outcome. AdamW, gradient clipping, validation-loss checkpoint selection, and early stopping are used.

## Important limitations

1. **Synthetic only:** the included simulator is artificial. It has latent concept mastery, learner ability, difficulty, practice updates and forgetting, but it is not a validated model of actual student behaviour.
2. **No real-data validation:** no school, student, or official examination records are included.
3. **Probability is not mastery:** a predicted probability of answering a particular next item correctly should not be interpreted as a validated mastery score.
4. **No causal learning claim:** the project has not established that its recommendations improve learning outcomes.
5. **Limited robustness evidence:** a three-seed check is included, but the sample size is modest and all seeds use the same synthetic simulator. Larger multi-seed experiments and external benchmark evaluation remain future work.
6. **Not a foundation model:** this is a compact task-specific neural network, not an LLM or newly invented transformer architecture.

## Research grounding

This implementation is inspired by the knowledge-tracing problem and the Deep Knowledge Tracing formulation:

Piech, C. et al. (2015). *Deep Knowledge Tracing*. Advances in Neural Information Processing Systems 28. https://arxiv.org/abs/1506.05908

The model architecture and code in this repository are an independent experimental implementation. The cited work is research context, not a claim that the original authors built this repository.

## Suggested next experiments

- Reproduce metrics across at least five seeds and report mean ± standard deviation.
- Compare against Bayesian Knowledge Tracing, IRT, logistic regression, and simple historical baselines.
- Evaluate on a properly licensed public knowledge-tracing benchmark with student-level splits.
- Run calibration and subgroup analysis by concept and sequence length.
- Collect consented, anonymized RankIIT learner data before making product-level claims.
- Conduct a prospective study before claiming measurable learning gains.

## License

MIT for the original code in this repository. Third-party papers and any future external datasets or pretrained models retain their own licences and terms.
