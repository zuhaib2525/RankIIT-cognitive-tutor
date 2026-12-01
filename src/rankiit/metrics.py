"""Evaluation metrics for binary next-item prediction."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss, log_loss


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= left) & (y_prob < right if right < 1 else y_prob <= right)
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def binary_metrics(y_true, y_prob) -> dict[str, float | int]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob).astype(float), 1e-7, 1 - 1e-7)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy_at_0_5": float(accuracy_score(y_true, y_prob >= 0.5)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "ece_10_bins": expected_calibration_error(y_true, y_prob, 10),
        "n_predictions": int(len(y_true)),
    }
