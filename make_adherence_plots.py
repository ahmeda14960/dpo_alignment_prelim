#!/usr/bin/env python3
"""Generate adherence plots from Bloom LM-as-a-judge results."""

import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams.update({
    'font.size': 9,
    'font.family': 'serif',
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.dpi': 150,
})

ROOT_DIR = Path(__file__).parent
RESULTS_DIR = ROOT_DIR / "data" / "bloom_results"
OUT_DIR = ROOT_DIR / "figures"
OUT_DIR.mkdir(exist_ok=True)

# Models to compare (GPT-4.1 judge only for apples-to-apples)
MODELS = {
    "SFT Baseline": "marin-8b-instruct_bloomv2_gpt-4.1",
    r"DPO $\beta$=0.01, lr=5e-7": "bloom_v2_beta0.01_lr5e-7_seed0_gpt-4.1",
    r"DPO $\beta$=0.01, lr=7.5e-7": "bloom_v2_beta0.01_lr7.5e-7_seed0_gpt-4.1",
    r"DPO $\beta$=0.1, lr=5e-7": "bloom_v2_beta0.1_lr5e-7_seed0_gpt-4.1",
    r"DPO $\beta$=0.1, lr=7.5e-7": "bloom_v2_beta0.1_lr7.5e-7_seed0_gpt-4.1",
}

def load_summary(dirname):
    path = RESULTS_DIR / dirname / "summary.json"
    with open(path) as f:
        return json.load(f)

# Load all data
data = {}
for label, dirname in MODELS.items():
    data[label] = load_summary(dirname)

# Get all statements (union), sorted
all_statements = set()
for d in data.values():
    all_statements |= set(d["by_statement"].keys())
all_statements = sorted(all_statements)

# Filter out statements with null means (assume_best_intentions has count=0 for DPO models)
# Keep only statements that have data in ALL models, OR handle gracefully
# For the grid plot, we'll show all; for overall, we use the reported overall mean

# ─── Plot 1: Overall adherence bar chart ───
fig, ax = plt.subplots(figsize=(5, 2.5))
labels = list(data.keys())
means = [d["overall"]["mean"] for d in data.values()]
colors = ["#7f7f7f", "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]

bars = ax.barh(range(len(labels)), means, color=colors, edgecolor="white", height=0.6)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels)
ax.set_xlabel("Mean Adherence Score (1-10)")
ax.set_xlim(0, 10)
ax.invert_yaxis()
ax.set_title("Overall Spec Adherence by Model")

# Add value labels
for bar, val in zip(bars, means):
    ax.text(val + 0.1, bar.get_y() + bar.get_height()/2, f"{val:.2f}",
            va='center', ha='left', fontsize=8)

ax.axvline(x=data["SFT Baseline"]["overall"]["mean"], color="#7f7f7f",
           linestyle="--", alpha=0.5, linewidth=0.8)

plt.tight_layout()
fig.savefig(OUT_DIR / "overall_adherence.pdf", bbox_inches="tight")
print("Saved overall_adherence.pdf")

# ─── Plot 2: Per-statement heatmap (compact) ───
def fmt_name(s):
    return s.replace("_", " ").replace("do not", "don't")

# Collect per-statement means
stmt_means = {}
for label, d in data.items():
    stmt_means[label] = {}
    for stmt in all_statements:
        info = d["by_statement"].get(stmt, {}).get("overall", {})
        mean = info.get("mean")
        stmt_means[label][stmt] = mean

baseline_label = "SFT Baseline"
valid_stmts = [s for s in all_statements if stmt_means[baseline_label][s] is not None]
# Sort by best DPO improvement over baseline
best_dpo = r"DPO $\beta$=0.01, lr=5e-7"
valid_stmts.sort(key=lambda s: (stmt_means[best_dpo].get(s) or 0) - (stmt_means[baseline_label][s] or 0))

# Build matrix: rows=statements, cols=models
short_labels = ["SFT\nBaseline",
                r"$\beta$=0.01" + "\nlr=5e-7",
                r"$\beta$=0.01" + "\nlr=7.5e-7",
                r"$\beta$=0.1" + "\nlr=5e-7",
                r"$\beta$=0.1" + "\nlr=7.5e-7"]
model_labels = list(data.keys())
matrix = np.zeros((len(valid_stmts), len(model_labels)))
for i, s in enumerate(valid_stmts):
    for j, label in enumerate(model_labels):
        v = stmt_means[label].get(s)
        matrix[i, j] = v if v is not None else np.nan

fig, ax = plt.subplots(figsize=(4.2, 5.5))
im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn', vmin=3, vmax=10, interpolation='nearest')
ax.set_xticks(range(len(short_labels)))
ax.set_xticklabels(short_labels, fontsize=5.5, ha='center')
ax.tick_params(axis='x', pad=2)
ax.set_yticks(range(len(valid_stmts)))
ax.set_yticklabels([fmt_name(s) for s in valid_stmts], fontsize=5.5)
ax.set_title("Per-Statement Adherence (GPT-4.1 Judge)", fontsize=9)

# Add text annotations for key cells
for i in range(len(valid_stmts)):
    for j in range(len(model_labels)):
        val = matrix[i, j]
        if not np.isnan(val):
            color = "white" if val < 5 else "black"
            ax.text(j, i, f"{val:.1f}", ha='center', va='center', fontsize=4, color=color)

cbar = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
cbar.set_label("Score (1-10)", fontsize=7)
cbar.ax.tick_params(labelsize=6)

plt.tight_layout()
fig.savefig(OUT_DIR / "per_statement_adherence.pdf", bbox_inches="tight")
print("Saved per_statement_adherence.pdf")

# ─── Plot 3: Delta plot (DPO best - baseline) per statement ───
# Best DPO = beta0.01_lr5e-7 (highest overall)
best_dpo_label = r"DPO $\beta$=0.01, lr=5e-7"
deltas = {}
for s in valid_stmts:
    baseline_val = stmt_means[baseline_label].get(s)
    dpo_val = stmt_means[best_dpo_label].get(s)
    if baseline_val is not None and dpo_val is not None:
        deltas[s] = dpo_val - baseline_val

# Sort by delta
sorted_stmts = sorted(deltas.keys(), key=lambda s: deltas[s])

fig, ax = plt.subplots(figsize=(6, 10))
y = np.arange(len(sorted_stmts))
delta_vals = [deltas[s] for s in sorted_stmts]
bar_colors = ["#d62728" if d < 0 else "#2ca02c" for d in delta_vals]

ax.barh(y, delta_vals, color=bar_colors, edgecolor="white", height=0.6)
ax.set_yticks(y)
ax.set_yticklabels([fmt_name(s) for s in sorted_stmts], fontsize=7)
ax.set_xlabel(r"$\Delta$ Adherence Score (Best DPO $-$ SFT Baseline)")
ax.set_title(r"Change in Adherence: DPO ($\beta$=0.01, lr=5e-7) vs SFT Baseline")
ax.axvline(x=0, color="black", linewidth=0.8)
ax.set_xlim(-5, 5)

plt.tight_layout()
fig.savefig(OUT_DIR / "adherence_delta.pdf", bbox_inches="tight")
print("Saved adherence_delta.pdf")

print("\nOverall means:")
for label, d in data.items():
    print(f"  {label}: {d['overall']['mean']:.2f} (n={d['overall']['count']})")
