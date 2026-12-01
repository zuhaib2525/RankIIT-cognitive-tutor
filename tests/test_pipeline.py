import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rankiit.data import generate_synthetic_learners, split_by_student, SKILL_NAMES
from rankiit.model import QueryAwareKnowledgeTracer
from rankiit.pipeline import make_loader, save_checkpoint, load_checkpoint, predict_next_questions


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
