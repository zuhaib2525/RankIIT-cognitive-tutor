"""Training, evaluation, checkpointing and inference helpers."""
from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from .model import QueryAwareKnowledgeTracer
from .metrics import binary_metrics


def seed_everything(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_loader(data, batch_size=128, shuffle=False):
    skills, difficulty, correct = data
    # Input is event[t], target is event[t+1]. No target leakage.
    tensors = [
        torch.as_tensor(skills[:, :-1], dtype=torch.long),
        torch.as_tensor(correct[:, :-1], dtype=torch.long),
        torch.as_tensor(difficulty[:, :-1], dtype=torch.float32),
        torch.as_tensor(skills[:, 1:], dtype=torch.long),
        torch.as_tensor(difficulty[:, 1:], dtype=torch.float32),
        torch.as_tensor(correct[:, 1:], dtype=torch.float32),
    ]
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def _collect_predictions(model, loader, device):
    model.eval(); probs, labels, query_skills = [], [], []
    with torch.no_grad():
        for h_skill, h_correct, h_diff, q_skill, q_diff, target in loader:
            logits = model(h_skill.to(device), h_correct.to(device), h_diff.to(device),
                           q_skill.to(device), q_diff.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy().ravel())
            labels.append(target.numpy().ravel())
            query_skills.append(q_skill.numpy().ravel())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(query_skills)


def train_model(model, train_loader, validation_loader, epochs=18, learning_rate=1.5e-3,
                device="cpu", patience=5):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=2e-4)
    criterion = nn.BCEWithLogitsLoss()
    history = {"train_loss": [], "validation_loss": []}
    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train(); losses = []
        for batch in train_loader:
            h_skill, h_correct, h_diff, q_skill, q_diff, target = [x.to(device) for x in batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(h_skill, h_correct, h_diff, q_skill, q_diff)
            loss = criterion(logits, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); losses.append(float(loss.detach().cpu()))
        model.eval(); val_losses = []
        with torch.no_grad():
            for batch in validation_loader:
                h_skill, h_correct, h_diff, q_skill, q_diff, target = [x.to(device) for x in batch]
                val_losses.append(float(criterion(model(h_skill, h_correct, h_diff, q_skill, q_diff), target).cpu()))
        train_loss, val_loss = float(np.mean(losses)), float(np.mean(val_losses))
        history["train_loss"].append(train_loss); history["validation_loss"].append(val_loss)
        print(f"Epoch {epoch:02d}/{epochs} | train={train_loss:.4f} | validation={val_loss:.4f}")
        if val_loss < best_loss - 1e-4:
            best_loss, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break
    if best_state is not None: model.load_state_dict(best_state)
    return history


def evaluate_model(model, loader, device="cpu"):
    y_prob, y_true, q_skill = _collect_predictions(model, loader, device)
    return binary_metrics(y_true, y_prob), y_true, y_prob, q_skill


def historical_baseline(data, n_skills: int, global_prior: float):
    """Beta-smoothed personal per-skill historical accuracy baseline."""
    skills, _, correct = data
    probs, labels, query_skills = [], [], []
    alpha = 4.0
    for s_seq, y_seq in zip(skills, correct):
        counts = np.zeros(n_skills, dtype=np.float64)
        successes = np.zeros(n_skills, dtype=np.float64)
        for t in range(1, len(s_seq)):
            q = int(s_seq[t])
            probs.append((successes[q] + alpha * global_prior) / (counts[q] + alpha))
            labels.append(float(y_seq[t])); query_skills.append(q)
            prev = int(s_seq[t-1]); counts[prev] += 1; successes[prev] += float(y_seq[t-1])
    return np.asarray(probs), np.asarray(labels), np.asarray(query_skills)


def save_checkpoint(path, model, metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_skills": model.n_skills,
                "model_config": {"skill_dim": 24, "answer_dim": 8, "hidden_dim": 64, "dropout": 0.15},
                "metadata": metadata}, path)


def load_checkpoint(path, map_location="cpu"):
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model = QueryAwareKnowledgeTracer(payload["n_skills"], **payload["model_config"])
    model.load_state_dict(payload["state_dict"]); model.eval()
    return model, payload.get("metadata", {})


def predict_next_questions(model, history, difficulty=0.5, skill_names=None, device="cpu"):
    """Return predicted next-item correctness probabilities for each skill.

    history: iterable of dicts with skill_id, correct and difficulty fields.
    Probabilities are model predictions, not calibrated mastery scores.
    """
    if not history: raise ValueError("At least one interaction is required.")
    hs = torch.tensor([[int(x["skill_id"]) for x in history]], dtype=torch.long, device=device)
    hy = torch.tensor([[int(x["correct"]) for x in history]], dtype=torch.long, device=device)
    hd = torch.tensor([[float(x.get("difficulty", 0.5)) for x in history]], dtype=torch.float32, device=device)
    q_skills = torch.arange(model.n_skills, device=device).unsqueeze(0)
    q_diff = torch.full_like(q_skills, float(difficulty), dtype=torch.float32)
    # Evaluate one query per skill using the final causal state.
    model.eval()
    outputs = []
    with torch.no_grad():
        for skill in range(model.n_skills):
            qs = torch.full((1, hs.shape[1]), skill, dtype=torch.long, device=device)
            qd = torch.full((1, hs.shape[1]), float(difficulty), dtype=torch.float32, device=device)
            # The last output is the query after consuming the full history.
            p = model(hs, hy, hd, qs, qd)[0, -1].sigmoid().item()
            outputs.append(p)
    names = skill_names or [f"Skill {i}" for i in range(model.n_skills)]
    return sorted([{"skill_id": i, "skill": names[i], "predicted_correctness": float(outputs[i])}
                   for i in range(model.n_skills)], key=lambda x: x["predicted_correctness"])
