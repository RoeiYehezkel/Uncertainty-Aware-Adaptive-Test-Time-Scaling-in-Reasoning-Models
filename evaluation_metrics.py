"""Hardware-agnostic compute metrics (F_theo, S_CI) and DeltaAcc analysis."""

from collections import defaultdict
from typing import Any, Dict, List, Sequence

from adaptive_controller import ControllerDecision
from config import ExperimentConfig
from verification import grade_answer


def compute_f_theo(
    param_count: int,
    avg_total_tokens: float,
    ctx_len: int,
    avg_gen_samples: float,
) -> float:
    """Compute Theoretical FLOPs: 2 * M * min(T_bar_total, L_ctx) * G_bar."""
    effective_tokens = min(max(0.0, avg_total_tokens), float(ctx_len))
    return 2.0 * float(param_count) * effective_tokens * max(0.0, avg_gen_samples)


def compute_s_ci(
    avg_gen_samples: float,
    avg_base_tokens: float,
    avg_verif_calls: float,
    alpha: float = 0.1,
    kappa: float = 1_000_000.0,
) -> float:
    """Compute Compute Intensity: G_bar * T_bar * (1 + alpha * C_bar) / kappa."""
    return (
        max(0.0, avg_gen_samples)
        * max(0.0, avg_base_tokens)
        * (1.0 + alpha * max(0.0, avg_verif_calls))
        / kappa
    )


def decisions_to_rows(decisions: Sequence[ControllerDecision]) -> List[Dict[str, Any]]:
    """Grade ControllerDecision records offline into flat metric dictionaries."""
    rows: List[Dict[str, Any]] = []
    for d in decisions:
        rows.append(
            {
                "problem_id": d.problem_id,
                "dataset": d.dataset,
                "level": d.level if d.level is not None else -1,
                "method": d.method,
                "route": d.route,
                "final_answer": d.final_answer,
                "initial_answer": d.initial_answer,
                "ground_truth": d.ground_truth,
                "final_correct": int(grade_answer(d.final_answer, d.ground_truth)),
                "initial_correct": int(grade_answer(d.initial_answer, d.ground_truth)),
                "num_samples": d.num_samples,
                "total_tokens": d.total_tokens,
                "thinking_tokens": d.thinking_tokens,
                "verifier_calls": d.verifier_calls,
                "initial_entropy": d.initial_entropy,
            }
        )
    return rows


def _summarize_group(
    method: str,
    group: Sequence[Dict[str, Any]],
    cfg: ExperimentConfig,
) -> Dict[str, Any]:
    """Compute accuracy and hardware-agnostic compute summary for one method."""
    n = len(group)
    avg_tok = sum(r["total_tokens"] for r in group) / n
    avg_think = sum(r["thinking_tokens"] for r in group) / n
    avg_k = sum(r["num_samples"] for r in group) / n
    avg_c = sum(r["verifier_calls"] for r in group) / n
    acc = sum(r["final_correct"] for r in group) / n
    pass1 = sum(r["initial_correct"] for r in group) / n
    early = sum(1 for r in group if r["num_samples"] == 1) / n
    avg_base_tok = avg_tok / max(avg_k, 1e-8)
    f_theo = compute_f_theo(cfg.model.param_count, avg_tok, cfg.model.context_length, avg_k)
    s_ci = compute_s_ci(
        avg_k, avg_base_tok, avg_c, cfg.compute.alpha_verif_penalty, cfg.compute.kappa_scale
    )
    return {
        "method": method,
        "count": n,
        "accuracy": acc,
        "pass_at_1": pass1,
        "delta_acc": acc - pass1,
        "avg_tokens": avg_tok,
        "avg_thinking_tokens": avg_think,
        "avg_samples": avg_k,
        "avg_verif_calls": avg_c,
        "early_exit_rate": early,
        "f_theo": f_theo,
        "s_ci": s_ci,
    }


def summarize_methods(
    rows: Sequence[Dict[str, Any]],
    cfg: ExperimentConfig,
) -> List[Dict[str, Any]]:
    """Aggregate accuracy, F_theo, S_CI, and early-exit rate per method."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["method"])].append(row)
    return [_summarize_group(method, grp, cfg) for method, grp in sorted(grouped.items())]


def compute_delta_acc_by_uncertainty_bin(
    rows: Sequence[Dict[str, Any]],
    n_bins: int = 5,
) -> List[Dict[str, Any]]:
    """Measure DeltaAcc = final_acc - initial_acc across entropy quantile bins."""
    if not rows or n_bins <= 0:
        return []
    ordered = sorted(rows, key=lambda r: float(r["initial_entropy"]))
    total = len(ordered)
    k_bins = min(n_bins, total)
    results: List[Dict[str, Any]] = []
    for idx in range(k_bins):
        start = (idx * total) // k_bins
        end = ((idx + 1) * total) // k_bins
        chunk = ordered[start:end]
        if not chunk:
            continue
        p1 = sum(r["initial_correct"] for r in chunk) / len(chunk)
        fin = sum(r["final_correct"] for r in chunk) / len(chunk)
        ents = [float(r["initial_entropy"]) for r in chunk]
        results.append(
            {
                "bin": idx + 1,
                "count": len(chunk),
                "entropy_min": min(ents),
                "entropy_max": max(ents),
                "mean_entropy": sum(ents) / len(ents),
                "pass_at_1": p1,
                "final_acc": fin,
                "delta_acc": fin - p1,
            }
        )
    return results


def breakdown_by_difficulty(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Break down accuracy, thinking tokens, and samples by MATH level / dataset."""
    grouped: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset"]), int(row["level"]))].append(row)
    out: List[Dict[str, Any]] = []
    for (dataset, level), grp in sorted(grouped.items()):
        n = len(grp)
        out.append(
            {
                "dataset": dataset,
                "level": level,
                "count": n,
                "accuracy": sum(r["final_correct"] for r in grp) / n,
                "pass_at_1": sum(r["initial_correct"] for r in grp) / n,
                "avg_thinking_tokens": sum(r["thinking_tokens"] for r in grp) / n,
                "avg_samples": sum(r["num_samples"] for r in grp) / n,
            }
        )
    return out
