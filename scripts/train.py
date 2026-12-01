from __future__ import annotations
import argparse, json, sys, csv
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rankiit.data import generate_synthetic_learners, split_by_student, SKILL_NAMES
from rankiit.model import QueryAwareKnowledgeTracer
from rankiit.pipeline import seed_everything, make_loader, train_model, evaluate_model, historical_baseline, save_checkpoint
from rankiit.metrics import binary_metrics


def main():
    parser = argparse.ArgumentParser(description="Train RankIIT's query-aware knowledge tracer.")
    parser.add_argument("--students", type=int, default=3600)
    parser.add_argument("--sequence-length", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", default=str(ROOT / "artifacts"))
    args = parser.parse_args()
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | Seed: {args.seed}")

    data = generate_synthetic_learners(args.students, args.sequence_length, len(SKILL_NAMES), args.seed)
    split = split_by_student(*data, seed=args.seed)
    train_loader = make_loader(split.train, args.batch_size, shuffle=True)
    val_loader = make_loader(split.validation, args.batch_size)
    test_loader = make_loader(split.test, args.batch_size)

    model = QueryAwareKnowledgeTracer(len(SKILL_NAMES))
    history = train_model(model, train_loader, val_loader, epochs=args.epochs, device=device)
    model_metrics, y_true, y_prob, q_skills = evaluate_model(model, test_loader, device)
    global_prior = float(np.mean(split.train[2][:, 1:]))
    base_prob, base_y, base_q = historical_baseline(split.test, len(SKILL_NAMES), global_prior)
    baseline_metrics = binary_metrics(base_y, base_prob)

    metadata = {
        "project": "RankIIT Cognitive Engine",
        "model": "QueryAwareKnowledgeTracer",
        "data": "synthetic educational interaction simulation",
        "seed": args.seed,
        "students": args.students,
        "sequence_length": args.sequence_length,
        "skills": SKILL_NAMES,
        "limitations": [
            "Synthetic data only; no real student or official JEE records were used.",
            "Predicted correctness is not a validated mastery score.",
            "No causal learning-gain or classroom effectiveness study has been conducted.",
            "The architecture is an experimental implementation inspired by knowledge-tracing research, not a new foundation model."
        ]
    }
    save_checkpoint(out / "rankiit_cognitive_engine.pt", model, metadata)
    report = {"metadata": metadata, "model_metrics": model_metrics,
              "historical_baseline_metrics": baseline_metrics,
              "training_history": history,
              "comparison": {"roc_auc_delta_vs_baseline": model_metrics["roc_auc"] - baseline_metrics["roc_auc"],
                             "brier_delta_vs_baseline": model_metrics["brier_score"] - baseline_metrics["brier_score"]}}
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=2))
    with (out / "training_history.csv").open("w", newline="") as f:
        writer = csv.writer(f); writer.writerow(["epoch", "train_loss", "validation_loss"])
        writer.writerows(zip(range(1, len(history["train_loss"])+1), history["train_loss"], history["validation_loss"]))

    # Per-concept diagnostics on the held-out student split.
    rows = []
    for i, name in enumerate(SKILL_NAMES):
        mask = q_skills == i
        if mask.any():
            rows.append({"skill": name, "n": int(mask.sum()),
                         "observed_accuracy": float(y_true[mask].mean()),
                         "mean_predicted_correctness": float(y_prob[mask].mean())})
    (out / "concept_diagnostics.json").write_text(json.dumps(rows, indent=2))
    print("\nTEST RESULTS (held-out synthetic students)")
    print(json.dumps({"model": model_metrics, "baseline": baseline_metrics,
                      "roc_auc_delta": report["comparison"]["roc_auc_delta_vs_baseline"]}, indent=2))
    print(f"\nSaved artifacts to: {out}")

if __name__ == "__main__": main()
