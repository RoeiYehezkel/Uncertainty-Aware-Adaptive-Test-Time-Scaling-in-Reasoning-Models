"""Disjoint calibration sweeps and Pareto threshold selection (200-problem split)."""

from dataclasses import asdict, dataclass, replace
import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from config import ThresholdConfig, validate_thresholds


@dataclass(frozen=True)
class CalibrationRecord:
    """Offline rollout cache for one calibration problem to enable fast sweeps."""

    problem_id: str
    dataset: str
    level: Optional[int]
    initial_entropy: float
    initial_valid: bool
    initial_correct: bool
    initial_tokens: int
    tier4_correct: bool
    tier4_tokens: int
    tier16_correct: bool
    tier16_tokens: int


def _simulate_record(
    rec: CalibrationRecord,
    tau: float,
    tau_high: float,
    ceiling: Optional[float],
) -> Tuple[bool, float]:
    """Simulate (is_correct, total_tokens) for one record under candidate thresholds."""
    if rec.initial_valid and rec.initial_entropy <= tau:
        return (rec.initial_correct, float(rec.initial_tokens))
    if ceiling is not None and rec.initial_entropy > ceiling:
        return (rec.initial_correct, float(rec.initial_tokens))
    if rec.initial_valid and rec.initial_entropy <= tau_high:
        return (rec.tier4_correct, float(rec.tier4_tokens))
    return (rec.tier16_correct, float(rec.tier16_tokens))


def evaluate_threshold_point(
    records: Sequence[CalibrationRecord],
    tau: float,
    tau_high: float,
    ceiling: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate accuracy, avg tokens, and early-exit rate at one threshold point."""
    if not records:
        return {"tau": tau, "tau_high": tau_high, "accuracy": 0.0, "avg_tokens": 0.0, "early_exit_rate": 0.0}
    correct = 0
    tokens = 0.0
    early = 0
    for rec in records:
        ok, tok = _simulate_record(rec, tau, tau_high, ceiling)
        correct += int(ok)
        tokens += tok
        if (rec.initial_valid and rec.initial_entropy <= tau) or (
            ceiling is not None and rec.initial_entropy > ceiling
        ):
            early += 1
    n = len(records)
    return {
        "tau": float(tau),
        "tau_high": float(tau_high),
        "upper_entropy_ceiling": -1.0 if ceiling is None else float(ceiling),
        "accuracy": correct / n,
        "avg_tokens": tokens / n,
        "early_exit_rate": early / n,
    }


def sweep_routing_thresholds(
    records: Sequence[CalibrationRecord],
    tau_grid: Sequence[float],
    tau_high_grid: Sequence[float],
    ceiling_grid: Sequence[Optional[float]] = (None,),
) -> List[Dict[str, float]]:
    """Sweep valid (tau, tau_high, upper_entropy_ceiling) combinations on calibration."""
    rows: List[Dict[str, float]] = []
    for tau, tau_high, ceil in itertools.product(tau_grid, tau_high_grid, ceiling_grid):
        if tau_high < tau:
            continue
        if ceil is not None and ceil <= tau_high:
            continue
        rows.append(evaluate_threshold_point(records, tau, tau_high, ceil))
    return rows


def test_upper_entropy_ceiling(
    records: Sequence[CalibrationRecord],
    tau: float,
    tau_high: float,
    ceiling_grid: Sequence[Optional[float]],
) -> List[Dict[str, float]]:
    """Test whether cutting off extreme entropy avoids wasting unrecoverable FLOPs."""
    return [
        evaluate_threshold_point(records, tau, tau_high, ceil)
        for ceil in ceiling_grid
        if ceil is None or ceil > tau_high
    ]


def select_pareto_thresholds(
    sweep_rows: Sequence[Dict[str, float]],
    base_thresholds: ThresholdConfig,
    reference_accuracy: float,
    max_acc_drop: float = 0.02,
) -> ThresholdConfig:
    """Pick the lowest-token threshold setting within `max_acc_drop` of reference."""
    min_acc = reference_accuracy - max_acc_drop
    feasible = [r for r in sweep_rows if r["accuracy"] >= min_acc]
    pool = feasible if feasible else list(sweep_rows)
    if not pool:
        raise ValueError("Cannot select thresholds from an empty sweep.")
    best = min(pool, key=lambda r: (r["avg_tokens"], -r["accuracy"]))
    ceil_val = best["upper_entropy_ceiling"]
    selected = replace(
        base_thresholds,
        tau=float(best["tau"]),
        tau_high=float(best["tau_high"]),
        upper_entropy_ceiling=None if ceil_val < 0 else float(ceil_val),
    )
    validate_thresholds(selected)
    return selected


def save_calibration_report(
    best_cfg: ThresholdConfig,
    sweep_rows: Sequence[Dict[str, float]],
    out_dir: Path,
) -> None:
    """Persist tuned ThresholdConfig (JSON) and full sweep table (CSV)."""
    import csv

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "best_thresholds.json").open("w", encoding="utf-8") as fh:
        json.dump(asdict(best_cfg), fh, indent=2, sort_keys=True)
    if not sweep_rows:
        return
    fieldnames = list(sweep_rows[0].keys())
    with (out_dir / "calibration_sweep.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sweep_rows)
