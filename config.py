"""Experiment configuration and immutable schema for adaptive test-time scaling."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Dict, Optional, Tuple


MODEL_REGISTRY: Dict[str, Tuple[str, int, int]] = {
    "qwen3-4b": ("Qwen/Qwen3-4B", 4_000_000_000, 32_768),
    "r1-distill-1.5b": (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        1_500_000_000,
        32_768,
    ),
}


@dataclass(frozen=True)
class ModelConfig:
    """Immutable specification of a target reasoning model."""

    alias: str
    hf_id: str
    param_count: int
    context_length: int
    dtype: str = "bfloat16"
    use_4bit: bool = False
    temperature: float = 0.6
    top_p: float = 0.95
    max_new_tokens: int = 4096


@dataclass(frozen=True)
class ThresholdConfig:
    """Immutable entropy, verification, and stopping thresholds."""

    top_m_logprobs: int = 20
    intra_check_step: int = 256
    tau_intra: float = 0.25
    tau_intra_margin: float = 1.50
    tau: float = 0.45
    tau_high: float = 0.85
    gamma_consensus: float = 0.30
    lambda_weight: float = 1.00
    upper_entropy_ceiling: Optional[float] = None


@dataclass(frozen=True)
class DataConfig:
    """Immutable dataset and disjoint calibration/test split settings."""

    gsm8k_test_size: int = 1319
    math500_test_size: int = 500
    cal_gsm8k_size: int = 100
    cal_math_per_level: int = 20
    math_levels: Tuple[int, ...] = (1, 2, 3, 4, 5)
    seed: int = 42


@dataclass(frozen=True)
class ComputeConfig:
    """Immutable sampling tiers and hardware-agnostic cost constants."""

    sampling_tiers: Tuple[int, ...] = (4, 8)
    length_caps: Tuple[int, ...] = (512, 1024, 2048)
    alpha_verif_penalty: float = 0.1
    kappa_scale: float = 1_000_000.0


@dataclass(frozen=True)
class PathConfig:
    """Immutable output directory layout for artifacts and logs."""

    root_dir: Path = Path("outputs")
    logs_dir: Path = Path("outputs/logs")
    calibration_dir: Path = Path("outputs/calibration")
    metrics_dir: Path = Path("outputs/metrics")
    plots_dir: Path = Path("outputs/plots")


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level frozen container unifying all experiment settings."""

    model: ModelConfig
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    data: DataConfig = field(default_factory=DataConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    paths: PathConfig = field(default_factory=PathConfig)


def validate_thresholds(cfg: ThresholdConfig) -> None:
    """Validate logical ordering and bounds of entropy thresholds.

    Args:
        cfg: ThresholdConfig instance to verify.

    Raises:
        ValueError: If any threshold violates its mathematical invariant.
    """
    # Need at least two log-probs to compute a top-2 margin.
    if cfg.top_m_logprobs < 2:
        raise ValueError("top_m_logprobs must be >= 2.")
    if cfg.intra_check_step <= 0:
        raise ValueError("intra_check_step must be positive.")
    if cfg.tau_high < cfg.tau:
        raise ValueError("tau_high must be >= tau.")
    if cfg.tau < 0 or cfg.tau_intra < 0:
        raise ValueError("Entropy thresholds must be non-negative.")
    # Ceiling, if enabled, must sit above the high-uncertainty routing gate.
    if (
        cfg.upper_entropy_ceiling is not None
        and cfg.upper_entropy_ceiling <= cfg.tau_high
    ):
        raise ValueError("upper_entropy_ceiling must exceed tau_high.")


def build_default_config(
    model_alias: str,
    use_4bit: bool = False,
    root_dir: Optional[Path] = None,
) -> ExperimentConfig:
    """Construct a validated default ExperimentConfig for a known model.

    Args:
        model_alias: Registry key ('qwen3-4b' or 'r1-distill-1.5b').
        use_4bit: Enable bitsandbytes 4-bit fallback when VRAM is tight.
        root_dir: Optional custom root directory for experiment outputs.

    Returns:
        Validated immutable ExperimentConfig.

    Raises:
        ValueError: If model_alias is not registered in MODEL_REGISTRY.
    """
    key = model_alias.strip().lower()
    if key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model_alias '{model_alias}'. Choose: {valid}.")
    hf_id, params, ctx_len = MODEL_REGISTRY[key]
    model_cfg = ModelConfig(
        alias=key,
        hf_id=hf_id,
        param_count=params,
        context_length=ctx_len,
        use_4bit=use_4bit,
    )
    paths = _build_path_config(root_dir) if root_dir else PathConfig()
    cfg = ExperimentConfig(model=model_cfg, paths=paths)
    validate_thresholds(cfg.thresholds)
    return cfg


def _build_path_config(root: Path) -> PathConfig:
    """Derive standard artifact subdirectories under a given root path."""
    return PathConfig(
        root_dir=root,
        logs_dir=root / "logs",
        calibration_dir=root / "calibration",
        metrics_dir=root / "metrics",
        plots_dir=root / "plots",
    )


def ensure_output_dirs(cfg: ExperimentConfig) -> None:
    """Create all configured output directories if they do not exist."""
    for folder in (
        cfg.paths.root_dir,
        cfg.paths.logs_dir,
        cfg.paths.calibration_dir,
        cfg.paths.metrics_dir,
        cfg.paths.plots_dir,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def save_config_snapshot(cfg: ExperimentConfig, path: Path) -> None:
    """Serialize an ExperimentConfig to JSON for exact reproducibility.

    Args:
        cfg: Frozen ExperimentConfig to persist.
        path: Destination JSON file path.
    """
    raw = asdict(cfg)
    # Convert Path objects to POSIX strings so json.dump succeeds cleanly.
    raw["paths"] = {k: str(v) for k, v in raw["paths"].items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(raw, handle, indent=2, sort_keys=True)


def load_config_snapshot(path: Path) -> ExperimentConfig:
    """Restore an immutable ExperimentConfig from a saved JSON snapshot.

    Args:
        path: Path to a JSON file created by save_config_snapshot.

    Returns:
        Reconstructed and validated ExperimentConfig instance.
    """
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    data = raw["data"]
    data["math_levels"] = tuple(data["math_levels"])
    comp = raw["compute"]
    comp["sampling_tiers"] = tuple(comp["sampling_tiers"])
    comp["length_caps"] = tuple(comp["length_caps"])
    paths = {k: Path(v) for k, v in raw["paths"].items()}
    cfg = ExperimentConfig(
        model=ModelConfig(**raw["model"]),
        thresholds=ThresholdConfig(**raw["thresholds"]),
        data=DataConfig(**data),
        compute=ComputeConfig(**comp),
        paths=PathConfig(**paths),
    )
    validate_thresholds(cfg.thresholds)
    return cfg
