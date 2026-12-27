"""Batched inference engine with top-m log-prob extraction and telemetry."""

from dataclasses import dataclass
import gc
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import ExperimentConfig


@dataclass(frozen=True)
class RolloutOutput:
    """Immutable output captured from a single generated reasoning rollout."""

    text: str
    token_ids: Tuple[int, ...]
    top_logprobs: Tuple[Tuple[float, ...], ...]
    num_thinking_tokens: int
    num_total_tokens: int
    stop_reason: str
    latency_sec: float


def count_thinking_tokens(text: str, total_tokens: int) -> int:
    """Estimate thinking tokens inside '<think>...</think>' tags if present.

    Args:
        text: Generated completion text.
        total_tokens: Total generated token count from the engine.

    Returns:
        Token count attributed to the reasoning phase.
    """
    if "<think>" not in text:
        return total_tokens
    end_idx = text.find("</think>")
    if end_idx == -1:
        return total_tokens
    ratio = len(text[: end_idx + len("</think>")]) / max(len(text), 1)
    return max(1, int(round(total_tokens * ratio)))


def extract_top_logprobs(
    raw_logprobs: Optional[List[Any]],
    top_m: int,
) -> Tuple[Tuple[float, ...], ...]:
    """Convert vLLM per-token logprob dicts into sorted descending float tuples.

    Args:
        raw_logprobs: Per-step logprob mappings returned by vLLM.
        top_m: Maximum number of top candidate log-probabilities to retain.

    Returns:
        Tuple of per-token descending log-probability tuples.
    """
    if not raw_logprobs:
        return ()
    parsed: List[Tuple[float, ...]] = []
    for step_map in raw_logprobs:
        if not step_map:
            parsed.append(())
            continue
        # Each value exposes `.logprob` in vLLM; sort descending for top-2 margin.
        vals = sorted((float(entry.logprob) for entry in step_map.values()), reverse=True)
        parsed.append(tuple(vals[:top_m]))
    return tuple(parsed)


def init_vllm_engine(cfg: ExperimentConfig, gpu_memory_utilization: float = 0.95) -> Any:
    """Initialize a real vLLM engine configured for FP16/BF16 batched rollouts.

    Args:
        cfg: Active experiment configuration.
        gpu_memory_utilization: Fraction of VRAM allocated to vLLM KV cache.

    Returns:
        Initialized vllm.LLM instance ready for inference.
    """
    from vllm import LLM

    return LLM(
        model=cfg.model.hf_id,
        dtype=cfg.model.dtype,
        max_model_len=min(cfg.model.context_length, cfg.model.max_new_tokens + 1024),
        gpu_memory_utilization=gpu_memory_utilization,
        seed=cfg.data.seed,
        trust_remote_code=True,
    )


def init_hf_fallback_engine(cfg: ExperimentConfig) -> Tuple[Any, Any]:
    """Initialize a 4-bit quantized Transformers fallback via bitsandbytes.

    Args:
        cfg: Active experiment configuration (uses cfg.model.hf_id).

    Returns:
        Tuple of (model, tokenizer) loaded on available CUDA device.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.hf_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.hf_id,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def _build_rollout_output(completion: Any, top_m: int, elapsed: float) -> RolloutOutput:
    """Pack a single vLLM completion object into an immutable RolloutOutput."""
    text = str(completion.text)
    tok_ids = tuple(int(t) for t in completion.token_ids)
    total = len(tok_ids)
    return RolloutOutput(
        text=text,
        token_ids=tok_ids,
        top_logprobs=extract_top_logprobs(getattr(completion, "logprobs", None), top_m),
        num_thinking_tokens=count_thinking_tokens(text, total),
        num_total_tokens=total,
        stop_reason=str(getattr(completion, "finish_reason", "unknown")),
        latency_sec=elapsed,
    )


def generate_single_chunk(
    engine: Any,
    prompt: str,
    max_new: int,
    temperature: float,
    top_p: float,
    top_m: int,
) -> RolloutOutput:
    """Generate a single bounded chunk for intra-trajectory stopping checks.

    Args:
        engine: Initialized vLLM LLM instance.
        prompt: Current prompt (problem plus any previously generated prefix).
        max_new: Maximum tokens to emit in this chunk (e.g., 256).
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        top_m: Number of top log-probabilities to capture per token.

    Returns:
        RolloutOutput for the generated continuation chunk.
    """
    from vllm import SamplingParams

    params = SamplingParams(
        n=1,
        max_tokens=max_new,
        temperature=temperature,
        top_p=top_p,
        logprobs=top_m,
    )
    t0 = time.perf_counter()
    outputs = engine.generate([prompt], params, use_tqdm=False)
    elapsed = time.perf_counter() - t0
    return _build_rollout_output(outputs[0].outputs[0], top_m, elapsed)


def generate_batch_rollouts(
    engine: Any,
    prompt: str,
    n: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_m: int,
) -> List[RolloutOutput]:
    """Generate `n` parallel rollouts for a single prompt with top-m logprobs.

    Args:
        engine: Initialized vLLM LLM instance.
        prompt: Input problem prompt string.
        n: Number of independent samples to generate in parallel.
        max_tokens: Maximum tokens per rollout.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        top_m: Number of top log-probabilities to capture per token.

    Returns:
        List of `n` RolloutOutput objects.
    """
    from vllm import SamplingParams

    params = SamplingParams(
        n=n,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        logprobs=top_m,
    )
    t0 = time.perf_counter()
    outputs = engine.generate([prompt], params, use_tqdm=False)
    elapsed = time.perf_counter() - t0
    # Divide total wall-clock latency evenly across the batched completions.
    per_sample = elapsed / max(n, 1)
    return [_build_rollout_output(comp, top_m, per_sample) for comp in outputs[0].outputs]


def generate_multi_prompt_rollouts(
    engine: Any,
    prompts: Sequence[str],
    n: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_m: int,
) -> List[List[RolloutOutput]]:
    """Generate `n` parallel rollouts for each prompt in a single vLLM call."""
    from vllm import SamplingParams

    if not prompts:
        return []
    params = SamplingParams(
        n=n,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        logprobs=top_m,
    )
    t0 = time.perf_counter()
    outputs = engine.generate(list(prompts), params, use_tqdm=False)
    elapsed = time.perf_counter() - t0
    per_sample = elapsed / max(len(prompts) * n, 1)
    return [
        [_build_rollout_output(comp, top_m, per_sample) for comp in req.outputs]
        for req in outputs
    ]

def snapshot_hardware_telemetry() -> Dict[str, float]:
    """Collect current CPU RAM and optional GPU VRAM usage via psutil/pynvml."""
    stats: Dict[str, float] = {
        "cpu_ram_used_gb": 0.0,
        "cpu_ram_percent": 0.0,
        "gpu_vram_used_gb": 0.0,
        "gpu_vram_total_gb": 0.0,
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        stats["cpu_ram_used_gb"] = vm.used / (1024**3)
        stats["cpu_ram_percent"] = float(vm.percent)
    except ImportError:
        pass
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        stats["gpu_vram_used_gb"] = mem.used / (1024**3)
        stats["gpu_vram_total_gb"] = mem.total / (1024**3)
    except Exception:
        # Gracefully leave VRAM at 0.0 when running without an NVML-visible GPU.
        pass
    return stats


def release_gpu_memory(engine: Any) -> None:
    """Release Python references and CUDA allocator cache between model runs."""
    del engine
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
