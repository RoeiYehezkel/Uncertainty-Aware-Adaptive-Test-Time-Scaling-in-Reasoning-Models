"""Complete 10-stage pipeline with shared rollout pool, tqdm, and CSV resume."""

import csv
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from adaptive_controller import ControllerDecision, solve_adaptive
from analysis_and_plots import (
    export_csv_table,
    export_failure_audit_samples,
    plot_delta_acc_vs_entropy,
    plot_entropy_distributions,
    plot_pareto_frontier,
)
from baselines import (
    run_batched_fixed_cot,
    run_batched_length_capped_cot,
    run_case_baseline,
    run_reasc_baseline,
    run_shared_pool_cons_and_cisc,
)
from calibration import (
    CalibrationRecord,
    save_calibration_report,
    select_pareto_thresholds,
    sweep_routing_thresholds,
)
from config import (
    ExperimentConfig,
    ThresholdConfig,
    build_default_config,
    ensure_output_dirs,
    save_config_snapshot,
)
from data_loader import MathProblem, prepare_all_splits
from evaluation_metrics import (
    breakdown_by_difficulty,
    compute_delta_acc_by_uncertainty_bin,
    decisions_to_rows,
    summarize_methods,
)
from inference_engine import (
    init_hf_fallback_engine,
    init_vllm_engine,
    release_gpu_memory,
    snapshot_hardware_telemetry,
)

try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:  # type: ignore[no-redef]
        """Minimal fallback context manager when tqdm is unavailable."""

        def __init__(self, total: int = 0, **_kwargs: Any) -> None:
            self.total = total

        def __enter__(self) -> "tqdm":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def update(self, _n: int = 1) -> None:
            return None

BatchRunner = Callable[[Any, Sequence[MathProblem], ExperimentConfig, Any], List[ControllerDecision]]
ResultKey = Tuple[str, str, str]


def setup_experiment(
    model_alias: str = "qwen3-4b",
    use_4bit: bool = False,
    root_dir: Optional[Path] = None,
) -> ExperimentConfig:
    """Build config, create output folders, and persist a JSON snapshot."""
    cfg = build_default_config(model_alias=model_alias, use_4bit=use_4bit, root_dir=root_dir)
    ensure_output_dirs(cfg)
    save_config_snapshot(cfg, cfg.paths.root_dir / "config_snapshot.json")
    return cfg


def load_verified_data(cfg: ExperimentConfig) -> Dict[str, List[MathProblem]]:
    """Load real GSM8K, MATH-500, and disjoint 200-problem calibration splits."""
    splits = prepare_all_splits(cfg)
    print(
        f"[data] calibration={len(splits['calibration'])}, "
        f"gsm8k_test={len(splits['gsm8k_test'])}, "
        f"math500_test={len(splits['math500_test'])}"
    )
    return splits


def load_model_engine(cfg: ExperimentConfig) -> Any:
    """Initialize the configured inference backend and log hardware telemetry."""
    engine = init_hf_fallback_engine(cfg) if cfg.model.use_4bit else init_vllm_engine(cfg)
    telemetry = snapshot_hardware_telemetry()
    print(
        f"[engine] model={cfg.model.hf_id}, "
        f"vram={telemetry['gpu_vram_used_gb']:.2f}/{telemetry['gpu_vram_total_gb']:.2f} GB"
    )
    return engine


def _wrap_sequential(
    single_fn: Callable[[Any, MathProblem, ExperimentConfig], ControllerDecision],
) -> BatchRunner:
    """Wrap a dynamic per-problem method with tqdm progress updates."""
    def _run(engine: Any, problems: Sequence[MathProblem], cfg: ExperimentConfig, bar: Any) -> List[ControllerDecision]:
        out: List[ControllerDecision] = []
        for problem in problems:
            out.append(single_fn(engine, problem, cfg))
            if bar is not None:
                bar.update(1)
        return out

    return _run


def build_method_plan(
    cfg: ExperimentConfig,
    batch_size: int = 32,
) -> List[Tuple[str, BatchRunner]]:
    """Return single-pass baselines, then adaptive baselines, with proposed last."""
    plan: List[Tuple[str, BatchRunner]] = []
    for cap in sorted(cfg.compute.length_caps):
        plan.append((f"len_cap_{cap}", lambda e, ps, c, b, t=cap: run_batched_length_capped_cot(e, ps, t, c, batch_size, b)))
    plan.append(("fixed_cot_k1", lambda e, ps, c, b: run_batched_fixed_cot(e, ps, c, batch_size, b)))
    plan.append(("reasc", _wrap_sequential(run_reasc_baseline)))
    plan.append(("case", _wrap_sequential(run_case_baseline)))
    plan.append(("adaptive_proposed", _wrap_sequential(solve_adaptive)))
    return plan


def load_completed_keys(csv_path: Path) -> Set[ResultKey]:
    """Read completed (model_alias, split, method) keys from an existing CSV."""
    if not csv_path.exists():
        return set()
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return {
            (str(r.get("model_alias", "")), str(r.get("split", "")), str(r.get("method", "")))
            for r in csv.DictReader(handle)
        }


def run_single_method_with_progress(
    engine: Any,
    problems: Sequence[MathProblem],
    cfg: ExperimentConfig,
    method_name: str,
    runner: BatchRunner,
    split_name: str,
) -> Tuple[List[ControllerDecision], float]:
    """Execute one method over a split with a tqdm bar tracking time and ETA."""
    print(f"\n[{cfg.model.alias} | {split_name}] Starting {method_name} ({len(problems)} examples)")
    start = time.perf_counter()
    with tqdm(total=len(problems), desc=f"{split_name}:{method_name}", unit="ex", leave=True) as bar:
        decisions = runner(engine, problems, cfg, bar)
    return (decisions, time.perf_counter() - start)


def _record_method_result(
    decisions: Sequence[ControllerDecision],
    cfg: ExperimentConfig,
    split_name: str,
    method_name: str,
    elapsed: float,
    shared_csv_path: Optional[Path],
) -> Dict[str, Any]:
    """Summarize one completed method, print status, and checkpoint to CSV."""
    row = summarize_methods(decisions_to_rows(decisions), cfg)[0]
    row.update({"model_alias": cfg.model.alias, "split": split_name, "elapsed_sec": elapsed})
    print(
        f"[done:{cfg.model.alias}|{split_name}|{method_name}] "
        f"acc={row['accuracy']:.3f}, dAcc={row['delta_acc']:+.3f}, "
        f"S_CI={row['s_ci']:.4f}, tok={row['avg_tokens']:.1f}, time={elapsed:.1f}s"
    )
    if shared_csv_path is not None:
        upsert_model_results_csv([row], shared_csv_path)
    return row


def _run_shared_pool_stage(
    engine: Any,
    problems: Sequence[MathProblem],
    cfg: ExperimentConfig,
    split_name: str,
    done_keys: Set[ResultKey],
    shared_csv_path: Optional[Path],
    pool_batch_size: int = 1,
) -> Tuple[List[ControllerDecision], List[Dict[str, Any]]]:
    """Run one shared k=max(tiers) pool and save all missing cons@k/cisc@k rows."""
    tiers = sorted(cfg.compute.sampling_tiers)
    names = [n for k in tiers for n in (f"fixed_cons@{k}", f"cisc@{k}")]
    missing = [n for n in names if (cfg.model.alias, split_name, n) not in done_keys]
    if not missing:
        print(f"[skip:{cfg.model.alias}|{split_name}|shared_pool] all cons/cisc tiers already in CSV")
        return ([], [])
    print(f"\n[{cfg.model.alias} | {split_name}] Starting shared_pool k={tiers[-1]} for {missing}")
    start = time.perf_counter()
    with tqdm(total=len(problems), desc=f"{split_name}:pool@{tiers[-1]}", unit="ex", leave=True) as bar:
        pooled = run_shared_pool_cons_and_cisc(engine, problems, tiers, cfg, pool_batch_size, bar)
    elapsed = time.perf_counter() - start
    decs: List[ControllerDecision] = []
    rows: List[Dict[str, Any]] = []
    for name in missing:
        decs.extend(pooled[name])
        rows.append(_record_method_result(pooled[name], cfg, split_name, name, elapsed, shared_csv_path))
        done_keys.add((cfg.model.alias, split_name, name))
    return (decs, rows)


def run_ordered_methods(
    engine: Any,
    problems: Sequence[MathProblem],
    cfg: ExperimentConfig,
    split_name: str,
    method_plan: Optional[Sequence[Tuple[str, BatchRunner]]] = None,
    batch_size: int = 32,
    shared_csv_path: Optional[Path] = None,
    resume: bool = True,
    use_shared_pool: bool = True,
    pool_batch_size: int = 1,
) -> Tuple[List[ControllerDecision], List[Dict[str, Any]]]:
    """Run baselines in order (optional shared pool for cons/cisc) with CSV resume."""
    plan = list(method_plan) if method_plan is not None else build_method_plan(cfg, batch_size=batch_size)
    done_keys = load_completed_keys(shared_csv_path) if (resume and shared_csv_path) else set()
    all_decs: List[ControllerDecision] = []
    summary_rows: List[Dict[str, Any]] = []
    pool_done = not use_shared_pool
    for method_name, runner in plan:
        if not pool_done and method_name == "reasc":
            pd, pr = _run_shared_pool_stage(engine, problems, cfg, split_name, done_keys, shared_csv_path, pool_batch_size)
            all_decs.extend(pd); summary_rows.extend(pr); pool_done = True
        key = (cfg.model.alias, split_name, method_name)
        if key in done_keys:
            print(f"[skip:{cfg.model.alias}|{split_name}|{method_name}] already in {shared_csv_path}")
            continue
        decs, elapsed = run_single_method_with_progress(engine, problems, cfg, method_name, runner, split_name)
        all_decs.extend(decs)
        summary_rows.append(_record_method_result(decs, cfg, split_name, method_name, elapsed, shared_csv_path))
        done_keys.add(key)
    return (all_decs, summary_rows)


def upsert_model_results_csv(
    new_rows: Sequence[Dict[str, Any]],
    csv_path: Path,
) -> List[Dict[str, Any]]:
    """Merge new summary rows into a shared cross-model CSV without duplicates."""
    if not new_rows:
        return []
    existing: List[Dict[str, Any]] = []
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    new_keys = {(str(r["model_alias"]), str(r["split"]), str(r["method"])) for r in new_rows}
    kept = [
        row for row in existing
        if (str(row.get("model_alias", "")), str(row.get("split", "")), str(row.get("method", ""))) not in new_keys
    ]
    merged = kept + [dict(r) for r in new_rows]
    export_csv_table(merged, csv_path)
    print(f"[csv] updated {csv_path} (total_rows={len(merged)})")
    return merged


def run_calibration_stage(
    records: Sequence[CalibrationRecord],
    cfg: ExperimentConfig,
) -> ThresholdConfig:
    """Run threshold sweep strictly on cached calibration records and save report."""
    sweep = sweep_routing_thresholds(
        records,
        tau_grid=(0.20, 0.35, 0.45, 0.60),
        tau_high_grid=(0.65, 0.85, 1.10),
        ceiling_grid=(None, 1.40, 1.80),
    )
    ref_acc = sum(int(r.tier16_correct) for r in records) / max(len(records), 1)
    best = select_pareto_thresholds(sweep, cfg.thresholds, ref_acc, max_acc_drop=0.02)
    save_calibration_report(best, sweep, cfg.paths.calibration_dir)
    print(f"[calibration] best tau={best.tau}, tau_high={best.tau_high}, ceiling={best.upper_entropy_ceiling}")
    return best


def run_evaluation_stage(
    decisions: Sequence[ControllerDecision],
    cfg: ExperimentConfig,
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute method summaries, DeltaAcc entropy bins, and difficulty breakdowns."""
    rows = decisions_to_rows(decisions)
    summary = summarize_methods(rows, cfg)
    bins = compute_delta_acc_by_uncertainty_bin(rows, n_bins=5)
    diff = breakdown_by_difficulty(rows)
    return {"rows": rows, "summary": summary, "entropy_bins": bins, "difficulty": diff}


def run_reporting_stage(
    eval_out: Dict[str, List[Dict[str, Any]]],
    cfg: ExperimentConfig,
) -> None:
    """Save CSV tables, publication plots, and failure-mode audit samples."""
    export_csv_table(eval_out["summary"], cfg.paths.metrics_dir / "summary.csv")
    export_csv_table(eval_out["entropy_bins"], cfg.paths.metrics_dir / "delta_acc_bins.csv")
    export_csv_table(eval_out["difficulty"], cfg.paths.metrics_dir / "difficulty.csv")
    export_failure_audit_samples(eval_out["rows"], cfg.paths.logs_dir / "failure_audit.csv")
    plot_pareto_frontier(eval_out["summary"], cfg.paths.plots_dir / "pareto_s_ci.png")
    plot_entropy_distributions(eval_out["rows"], cfg.paths.plots_dir / "entropy_hist.png")
    plot_delta_acc_vs_entropy(eval_out["entropy_bins"], cfg.paths.plots_dir / "delta_acc_vs_entropy.png")
    print(f"[report] saved CSVs and plots under {cfg.paths.root_dir}")


def run_full_experiment(
    model_alias: str = "qwen3-4b",
    use_4bit: bool = False,
    root_dir: Optional[Path] = None,
    shared_csv_path: Path = Path("outputs/results_all_models.csv"),
    run_test_splits: bool = True,
    batch_size: int = 32,
    pool_batch_size: int = 1,
    resume: bool = True,
    max_cal_problems: Optional[int] = None,
    max_test_problems: Optional[int] = None,
) -> Dict[str, Any]:
    """Run baselines (with shared k=16 pool) then proposed method with CSV resume."""
    model_root = (root_dir or Path("outputs")) / model_alias
    cfg = setup_experiment(model_alias=model_alias, use_4bit=use_4bit, root_dir=model_root)
    splits = load_verified_data(cfg)
    engine = load_model_engine(cfg)
    cal_data = splits["calibration"][:max_cal_problems]
    eval_dec, all_summary = run_ordered_methods(engine, cal_data, cfg, "calibration", None, batch_size, shared_csv_path, resume, True, pool_batch_size)
    if run_test_splits:
        for name in ("gsm8k_test", "math500_test"):
            subset = splits[name][:max_test_problems]
            dec, summ = run_ordered_methods(engine, subset, cfg, name, None, batch_size, shared_csv_path, resume, True, pool_batch_size)
            all_summary.extend(summ); eval_dec.extend(dec)
    if eval_dec:
        run_reporting_stage(run_evaluation_stage(eval_dec, cfg), cfg)
    release_gpu_memory(engine)
    return {"config": cfg, "summary": all_summary, "shared_csv": shared_csv_path}


def run_pipeline(
    model_alias: str = "qwen3-4b",
    use_4bit: bool = False,
    root_dir: Optional[Path] = None,
    load_engine: bool = False,
    smoke_check: bool = False,
) -> Dict[str, Any]:
    """Run a quick single-problem pipeline check or data-only load."""
    cfg = setup_experiment(model_alias=model_alias, use_4bit=use_4bit, root_dir=root_dir)
    splits = load_verified_data(cfg)
    engine = load_model_engine(cfg) if load_engine else None
    eval_out = None
    if engine is not None and smoke_check:
        decisions, _ = run_ordered_methods(engine, [splits["calibration"][0]], cfg, "smoke", resume=False)
        eval_out = run_evaluation_stage(decisions, cfg)
        run_reporting_stage(eval_out, cfg)
    return {"config": cfg, "splits": splits, "engine": engine, "evaluation": eval_out}


if __name__ == "__main__":
    run_full_experiment(model_alias="qwen3-4b", use_4bit=False, run_test_splits=True, batch_size=32, pool_batch_size=1, resume=True)
