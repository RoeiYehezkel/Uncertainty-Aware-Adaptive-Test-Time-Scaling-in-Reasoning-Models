"""Publication-ready visualizations and failure-mode CSV auditing."""

import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def export_csv_table(rows: Sequence[Dict[str, Any]], out_path: Path) -> None:
    """Write a sequence of flat metric dicts to CSV cleanly."""
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_pareto_frontier(
    summary_rows: Sequence[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot Accuracy vs. Compute Intensity (S_CI) across all evaluated methods."""
    if not summary_rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    for row in summary_rows:
        is_ours = row["method"] == "adaptive_proposed"
        color = "#C26D10" if is_ours else "#1F5AA6"
        size = 120 if is_ours else 65
        ax.scatter(row["s_ci"], row["accuracy"], s=size, color=color, zorder=3)
        ax.annotate(
            row["method"],
            (row["s_ci"], row["accuracy"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_xlabel("Compute Intensity (S_CI, lower is better)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs. Compute Intensity (S_CI) Pareto Trade-off")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_entropy_distributions(
    rows: Sequence[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Compare initial trace entropy histograms for correct vs. wrong answers."""
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    correct_h = [float(r["initial_entropy"]) for r in rows if r["initial_correct"] == 1]
    wrong_h = [float(r["initial_entropy"]) for r in rows if r["initial_correct"] == 0]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=180)
    if correct_h:
        ax.hist(correct_h, bins=20, alpha=0.55, color="#1E7A55", label="Correct (pass@1)")
    if wrong_h:
        ax.hist(wrong_h, bins=20, alpha=0.55, color="#A82E4C", label="Incorrect (pass@1)")
    ax.set_xlabel("Initial Mean Token Entropy (H_bar)")
    ax.set_ylabel("Problem Count")
    ax.set_title("Initial Entropy Distribution: Correct vs. Incorrect Responses")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_delta_acc_vs_entropy(
    entropy_bins: Sequence[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot marginal gain DeltaAcc = cons@k - pass@1 across entropy bins."""
    if not entropy_bins:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"B{b['bin']}\n({b['mean_entropy']:.2f})" for b in entropy_bins]
    gains = [float(b["delta_acc"]) for b in entropy_bins]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=180)
    colors = ["#1E7A55" if g >= 0 else "#A82E4C" for g in gains]
    ax.bar(labels, gains, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.6)
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xlabel("Initial Entropy Quantile Bin (Mean H_bar)")
    ax.set_ylabel("DeltaAcc (final_acc - pass@1)")
    ax.set_title("Does Initial Uncertainty Predict Compute Benefit?")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def export_failure_audit_samples(
    rows: Sequence[Dict[str, Any]],
    out_path: Path,
    n_per_type: int = 20,
) -> List[Dict[str, Any]]:
    """Export confident errors and unrecoverable high-entropy failures to CSV."""
    wrong_init = [r for r in rows if r["initial_correct"] == 0]
    confident = sorted(wrong_init, key=lambda r: float(r["initial_entropy"]))[:n_per_type]
    wrong_final = [r for r in rows if r["final_correct"] == 0]
    unrec = sorted(wrong_final, key=lambda r: float(r["initial_entropy"]), reverse=True)[:n_per_type]
    audit_rows: List[Dict[str, Any]] = []
    for row in confident:
        audit_rows.append({"failure_type": "confident_error", **row})
    for row in unrec:
        audit_rows.append({"failure_type": "unrecoverable_high_entropy", **row})
    export_csv_table(audit_rows, out_path)
    return audit_rows
