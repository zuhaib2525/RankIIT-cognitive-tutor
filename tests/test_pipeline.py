import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rankiit.data import generate_synthetic_learners, split_by_student, SKILL_NAMES
from rankiit.model import QueryAwareKnowledgeTracer
from rankiit.metrics import binary_metrics
from rankiit.pipeline import (evaluate_model, historical_baseline, load_checkpoint, make_loader,
                              predict_next_questions, save_checkpoint)


def test_synthetic_generation_is_reproducible():
    a = generate_synthetic_learners(20, 8, seed=7)
    b = generate_synthetic_learners(20, 8, seed=7)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_split_has_expected_student_counts_and_no_shared_rows():
    data = generate_synthetic_learners(100, 10, seed=9)
    split = split_by_student(*data, seed=9)
    assert len(split.train[0]) == 70
    assert len(split.validation[0]) == 15
    assert len(split.test[0]) == 15
    # Splitting by full learner sequences: no exact row is repeated across partitions.
    row_sets = [set(map(tuple, x[0])) for x in split]
    assert not (row_sets[0] & row_sets[1])
    assert not (row_sets[0] & row_sets[2])


def test_model_shapes_and_causal_mask():
    torch.manual_seed(4)
    model = QueryAwareKnowledgeTracer(n_skills=5)
    hs = torch.tensor([[0, 1, 2, 3]])
    hy = torch.tensor([[1, 0, 1, 0]])
    hd = torch.tensor([[.2, .4, .5, .7]])
    qs = torch.tensor([[1, 2, 3, 4]])
    qd = torch.tensor([[.5, .5, .5, .5]])
    model.eval()
    out = model(hs, hy, hd, qs, qd)
    assert out.shape == (1, 4)
    # Changing the final history event must not change earlier time-step outputs.
    hs2 = hs.clone(); hs2[0, 3] = 4
    out2 = model(hs2, hy, hd, qs, qd)
    assert torch.allclose(out[:, :3], out2[:, :3], atol=1e-6)


def test_checkpoint_round_trip_and_recommendations(tmp_path):
    model = QueryAwareKnowledgeTracer(len(SKILL_NAMES))
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, {"seed": 11})
    restored, metadata = load_checkpoint(path)
    assert metadata["seed"] == 11
    history = [{"skill_id": 0, "correct": 1, "difficulty": .4},
               {"skill_id": 2, "correct": 0, "difficulty": .7}]
    recs = predict_next_questions(restored, history, skill_names=SKILL_NAMES)
    assert len(recs) == len(SKILL_NAMES)
    assert recs[0]["predicted_correctness"] <= recs[-1]["predicted_correctness"]
    assert all(0 <= x["predicted_correctness"] <= 1 for x in recs)


@pytest.mark.parametrize("step", range(1, 6))
def test_prediction_ignores_everything_after_its_own_step(step):
    torch.manual_seed(0)
    model = QueryAwareKnowledgeTracer(n_skills=5).eval()
    skill, answer = torch.randint(5, (3, 6)), torch.randint(2, (3, 6))
    difficulty, query_skill, query_difficulty = torch.rand(3, 6), torch.randint(5, (3, 6)), torch.rand(3, 6)
    before = model(skill, answer, difficulty, query_skill, query_difficulty)

    skill[:, step:] = (skill[:, step:] + 1) % 5
    answer[:, step:] = 1 - answer[:, step:]
    difficulty[:, step:] = 1 - difficulty[:, step:]
    after = model(skill, answer, difficulty, query_skill, query_difficulty)
    assert torch.allclose(before[:, :step], after[:, :step], atol=1e-6)
    assert not torch.allclose(before[:, step:], after[:, step:], atol=1e-3)


def test_checkpoint_reproduces_the_published_report():
    report = json.loads((ROOT / "artifacts" / "evaluation_report.json").read_text())
    run = report["metadata"]
    data = generate_synthetic_learners(run["students"], run["sequence_length"], seed=run["seed"])
    split = split_by_student(*data, seed=run["seed"])

    model, _ = load_checkpoint(ROOT / "artifacts" / "rankiit_cognitive_engine.pt")
    metrics, *_ = evaluate_model(model, make_loader(split.test))
    assert metrics == pytest.approx(report["model_metrics"], abs=1e-4)

    prior = float(np.mean(split.train[2][:, 1:]))
    probabilities, outcomes, _ = historical_baseline(split.test, len(SKILL_NAMES), prior)
    assert binary_metrics(outcomes, probabilities) == pytest.approx(
        report["historical_baseline_metrics"], abs=1e-4)
