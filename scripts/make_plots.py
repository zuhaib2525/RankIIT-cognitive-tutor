from pathlib import Path
import json, csv
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
report = json.loads((ART / "evaluation_report.json").read_text())
h = report["training_history"]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.plot(range(1, len(h["train_loss"])+1), h["train_loss"], marker="o", label="Training loss")
ax.plot(range(1, len(h["validation_loss"])+1), h["validation_loss"], marker="o", label="Validation loss")
ax.set_title("RankIIT Cognitive Engine · Learning curve")
ax.set_xlabel("Epoch"); ax.set_ylabel("Binary cross-entropy")
ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
fig.savefig(ART / "training_curves.png", dpi=180); plt.close(fig)

names = ["ROC-AUC", "Accuracy", "Brier score", "Log loss"]
keys = ["roc_auc", "accuracy_at_0_5", "brier_score", "log_loss"]
model = report["model_metrics"]; base = report["historical_baseline_metrics"]
fig, axes = plt.subplots(1, 4, figsize=(12, 4))
for ax, name, key in zip(axes, names, keys):
    vals = [model[key], base[key]]
    ax.bar(["Model", "Baseline"], vals)
    ax.set_title(name); ax.tick_params(axis="x", labelrotation=20)
    ax.grid(axis="y", alpha=.2)
fig.suptitle("Held-out synthetic test set · lower is better for Brier and log loss", y=1.04)
fig.tight_layout(); fig.savefig(ART / "metric_comparison.png", dpi=180, bbox_inches="tight"); plt.close(fig)

multi_path = ART / "multi_seed_summary.json"
if multi_path.exists():
    multi = json.loads(multi_path.read_text())
    roles = ["model", "baseline"]
    labels = ["Query-aware model", "History baseline"]
    means = [multi["mean_std"][r]["roc_auc"]["mean"] for r in roles]
    stds = [multi["mean_std"][r]["roc_auc"]["std"] for r in roles]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(labels, means, yerr=stds, capsize=6)
    ax.set_ylim(0.5, 0.72); ax.set_ylabel("ROC-AUC")
    ax.set_title("Three-seed synthetic robustness check")
    ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(ART / "multi_seed_robustness.png", dpi=180); plt.close(fig)
