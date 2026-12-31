"""Generate figures from the explicit final body-audit summary and pair files."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "body_figures_final"
OUT.mkdir(exist_ok=True)
summary = json.loads((ROOT / "body_evaluation_results_final.json").read_text())
lookup = {
    (row["corpus"], row["model"]): row
    for row in summary["results"]
}
colors = {"MINILM": "#2563eb", "SPECTER": "#d97706"}
audit_paths = {
    key: ROOT / row["audit_path"]
    for key, row in lookup.items()
}
plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.dpi": 160})


def f1_from_data(data, threshold):
    labels = data.label_relevant.to_numpy(dtype=bool)
    predictions = data.similarity_score.to_numpy() >= threshold
    tp = np.sum(labels & predictions)
    fp = np.sum(~labels & predictions)
    fn = np.sum(labels & ~predictions)
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def confusion_counts(data, threshold):
    labels = data.label_relevant.to_numpy(dtype=bool)
    predictions = data.similarity_score.to_numpy() >= threshold
    return (
        int(np.sum(labels & predictions)),
        int(np.sum(~labels & predictions)),
        int(np.sum(~labels & ~predictions)),
        int(np.sum(labels & ~predictions)),
    )


# Figure 2: threshold sweeps use only ACL calibration queries.
fig, ax = plt.subplots(figsize=(7.2, 3.5))
for model in ("MINILM", "SPECTER"):
    data = pd.read_csv(audit_paths[("ACL", model)])
    calibration = data[data.split == "calibration"]
    thresholds = np.quantile(
        calibration.similarity_score.to_numpy(),
        np.linspace(0.05, 0.95, 120),
    )
    values = [f1_from_data(calibration, threshold) for threshold in thresholds]
    ax.plot(thresholds, values, label=model.title(), color=colors[model])
    ax.axvline(
        lookup[("ACL", model)]["threshold"],
        color=colors[model],
        linestyle="--",
        alpha=0.8,
    )
ax.set_title("ACL calibration F1 across similarity thresholds")
ax.set_xlabel("Cosine similarity threshold")
ax.set_ylabel("Micro F1")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "image2.png")
plt.close(fig)

# Figure 3: ranking metrics use all queries; F1 uses held-out test queries.
labels = ["Precision@5", "Recall@5", "MRR", "F1 (test)"]
x = np.arange(len(labels))
width = 0.18
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
for ax, corpus in zip(axes, ("ACL", "CS")):
    n = lookup[(corpus, "MINILM")]["queries"]
    ax.set_title(f"{corpus} body contexts (N={n})")
    for model_index, model in enumerate(("MINILM", "SPECTER")):
        row = lookup[(corpus, model)]
        values = [row["precision"], row["recall"], row["mrr"], row["f1"]]
        bars = ax.bar(
            x + (model_index - 0.5) * width,
            values,
            width,
            label=model.title(),
            color=colors[model],
        )
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("Score")
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / "image3.png")
plt.close(fig)

# Figure 4: ACL confusion matrices use the same held-out query-candidate pairs.
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
for ax, model in zip(axes, ("MINILM", "SPECTER")):
    data = pd.read_csv(audit_paths[("ACL", model)])
    data = data[data.split == "test"]
    row = lookup[("ACL", model)]
    tp, fp, tn, fn = confusion_counts(data, row["threshold"])
    matrix = np.array([[tp, fn], [fp, tn]])
    ax.imshow(matrix, cmap="Blues" if model == "MINILM" else "Oranges")
    ax.set_title(f"{model.title()} | F1={row['f1']:.4f}")
    ax.set_xticks([0, 1], ["Relevant", "Not relevant"])
    ax.set_yticks([0, 1], ["Relevant", "Not relevant"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for (i, j), value in np.ndenumerate(matrix):
        label = ("TP", "FN", "FP", "TN")[i * 2 + j]
        ax.text(
            j,
            i,
            f"{label}\n{value:,}",
            ha="center",
            va="center",
            fontweight="bold",
        )
fig.suptitle("ACL held-out confusion matrices (same query-candidate pairs)")
fig.tight_layout()
fig.savefig(OUT / "image4.png")
plt.close(fig)

# Figure 5: ACL distributions use unique contexts and exclude each source paper.
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
for ax, model in zip(axes, ("MINILM", "SPECTER")):
    data = pd.read_csv(audit_paths[("ACL", model)])
    row = lookup[("ACL", model)]
    ax.hist(data.similarity_score, bins=40, color=colors[model], alpha=0.85)
    ax.axvline(
        row["threshold"],
        color="black",
        linestyle="--",
        label=f'θ*={row["threshold"]:.4f}',
    )
    ax.set_title(f"{model.title()} (ACL; source excluded)")
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Frequency")
    ax.legend()
fig.suptitle("Cosine similarity distributions for unique ACL body contexts")
fig.tight_layout()
fig.savefig(OUT / "image5.png")
plt.close(fig)

# Figure 6: paired query-bootstrap differences show the model contrast directly.
fig, ax = plt.subplots(figsize=(7.5, 3.8))
rows = []
for corpus in ("ACL", "CS"):
    for metric, label in (("precision", "Precision@5"), ("mrr", "MRR")):
        value = summary["paired_differences"][corpus][metric]
        rows.append(
            (
                f"{corpus} {label}",
                value["difference_minilm_minus_specter"],
                value["ci95"],
            )
        )
for index, (label, value, interval) in enumerate(rows):
    ax.errorbar(
        value,
        index,
        xerr=[[value - interval[0]], [interval[1] - value]],
        fmt="o",
        capsize=4,
        color="#1f4e79",
    )
ax.axvline(0, color="black", linestyle="--", linewidth=1)
ax.set_yticks(range(len(rows)), [row[0] for row in rows])
ax.set_xlabel("MiniLM − SPECTER (95% paired query-bootstrap interval)")
ax.set_title("Paired ranking-metric differences")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "image6.png")
plt.close(fig)
print(OUT)
