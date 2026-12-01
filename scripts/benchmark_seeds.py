"""Repeat the synthetic experiment across independent RNG seeds."""
from __future__ import annotations
import json, sys, argparse
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rankiit.data import generate_synthetic_learners, split_by_student, SKILL_NAMES
from rankiit.model import QueryAwareKnowledgeTracer
from rankiit.pipeline import seed_everything, make_loader, train_model, evaluate_model, historical_baseline
from rankiit.metrics import binary_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--students", type=int, default=1400)
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    seeds = [13, 42, 2026]
    rows = []
    for seed in seeds:
        print(f"\n=== benchmark seed {seed} ===")
        seed_everything(seed)
        data = generate_synthetic_learners(n_students=args.students, seq_len=args.sequence_length, n_skills=len(SKILL_NAMES), seed=seed)
        split = split_by_student(*data, seed=seed)
        train_loader = make_loader(split.train, 128, True)
        val_loader = make_loader(split.validation, 128)
        test_loader = make_loader(split.test, 128)
        model = QueryAwareKnowledgeTracer(len(SKILL_NAMES))
        train_model(model, train_loader, val_loader, epochs=args.epochs, device="cuda" if torch.cuda.is_available() else "cpu", patience=4)
        model_metrics, y_true, y_prob, _ = evaluate_model(model, test_loader, device="cuda" if torch.cuda.is_available() else "cpu")
        prior = float(np.mean(split.train[2][:, 1:]))
        p_base, y_base, _ = historical_baseline(split.test, len(SKILL_NAMES), prior)
        baseline = binary_metrics(y_base, p_base)
        rows.append({"seed": seed, "model": model_metrics, "baseline": baseline,
                     "roc_auc_delta": model_metrics["roc_auc"] - baseline["roc_auc"],
                     "brier_delta": model_metrics["brier_score"] - baseline["brier_score"]})
        print("model AUC", model_metrics["roc_auc"], "baseline AUC", baseline["roc_auc"])
    metrics = ["roc_auc", "accuracy_at_0_5", "brier_score", "log_loss", "ece_10_bins"]
    summary = {"experiment": "3-seed synthetic robustness check", "seeds": seeds,
               "students_per_seed": args.students, "sequence_length": args.sequence_length,
               "results": rows, "mean_std": {}}
    for role in ["model", "baseline"]:
        summary["mean_std"][role] = {}
        for metric in metrics:
            values = [r[role][metric] for r in rows]
            summary["mean_std"][role][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
    summary["mean_std"]["roc_auc_delta"] = {"mean": float(np.mean([r["roc_auc_delta"] for r in rows])),
                                               "std": float(np.std([r["roc_auc_delta"] for r in rows], ddof=1))}
    out = ROOT / "artifacts" / "multi_seed_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print("\nSummary written to", out)
    print(json.dumps(summary["mean_std"], indent=2))

if __name__ == "__main__": main()
