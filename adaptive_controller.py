"""Two-level uncertainty-aware adaptive test-time scaling controller."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config import ExperimentConfig, ThresholdConfig
from data_loader import MathProblem
from inference_engine import (
    RolloutOutput,
    count_thinking_tokens,
    generate_batch_rollouts,
    generate_single_chunk,
)
from uncertainty_metrics import (
    UncertaintyProfile,
    aggregate_trace_uncertainty,
    find_answer_token_slice,
)
from verification import VerificationResult, verify_trace


@dataclass(frozen=True)
class ControllerDecision:
    """Standardized decision record shared by controller and all baselines."""

    problem_id: str
    dataset: str
    level: Optional[int]
    method: str
    route: str
    final_answer: Optional[str]
    ground_truth: str
    num_samples: int
    total_tokens: int
    thinking_tokens: int
    verifier_calls: int
    initial_entropy: float
    initial_answer: Optional[str]
    sample_answers: Tuple[Optional[str], ...]
    sample_entropies: Tuple[float, ...]


def format_problem_prompt(problem: MathProblem) -> str:
    """Format a benchmark problem with a consistent step-by-step CoT instruction."""
    return (
        f"Solve the following math problem step by step. "
        f"Put your final answer inside \\boxed{{}}.\n\nProblem: {problem.question}\nSolution:"
    )


def should_stop_intra_trajectory(
    profile: UncertaintyProfile,
    verif: VerificationResult,
    cfg: ThresholdConfig,
) -> bool:
    """Decide whether to stop a single CoT trace early to curb overthinking.

    Args:
        profile: Aggregated uncertainty profile for the trace prefix so far.
        verif: Runtime symbolic/numeric verification result on the prefix.
        cfg: Active threshold settings.

    Returns:
        True when a valid answer appears with low entropy and high margin.
    """
    return (
        verif.is_valid
        and profile.answer_entropy <= cfg.tau_intra
        and profile.mean_answer_margin >= cfg.tau_intra_margin
    )


def decide_target_tier_cap(
    init_entropy: float,
    verif_ok: bool,
    cfg: ExperimentConfig,
) -> Tuple[str, Tuple[int, ...]]:
    """Determine routing path and allowed progressive sample tiers.

    Returns:
        Tuple of (route_label, tuple_of_cumulative_sample_counts).
    """
    th = cfg.thresholds
    tiers = cfg.compute.sampling_tiers
    if verif_ok and init_entropy <= th.tau:
        return ("early_exit", (1,))
    if th.upper_entropy_ceiling is not None and init_entropy > th.upper_entropy_ceiling:
        return ("upper_ceiling_exit", (1,))
    # Failed verification overrides low entropy and forces parallel sampling.
    if verif_ok and init_entropy <= th.tau_high:
        return ("moderate_sampling", (tiers[0],))
    return ("high_sampling", tiers)


def weighted_majority_vote(
    answers: Sequence[Optional[str]],
    weights: Sequence[float],
) -> Tuple[Optional[str], float]:
    """Aggregate candidate answers by confidence weight and compute win margin.

    Args:
        answers: Extracted answer strings (None entries are ignored).
        weights: Non-negative confidence weights (e.g., exp(-lambda * H_bar)).

    Returns:
        Tuple of (winning_answer_or_None, normalized_margin_over_runner_up).
    """
    totals: Dict[str, float] = defaultdict(float)
    for ans, wt in zip(answers, weights):
        if ans is not None and wt > 0.0:
            totals[ans] += float(wt)
    if not totals:
        return (None, 0.0)
    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
    total_w = sum(totals.values())
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = (ranked[0][1] - runner_up) / total_w if total_w > 0.0 else 0.0
    return (ranked[0][0], margin)


def _merge_rollouts(prefix: Optional[RolloutOutput], chunk: RolloutOutput) -> RolloutOutput:
    """Append a newly generated chunk onto the running single-trace prefix."""
    if prefix is None:
        return chunk
    merged_text = prefix.text + chunk.text
    merged_ids = prefix.token_ids + chunk.token_ids
    merged_lps = prefix.top_logprobs + chunk.top_logprobs
    total = prefix.num_total_tokens + chunk.num_total_tokens
    return RolloutOutput(
        text=merged_text,
        token_ids=merged_ids,
        top_logprobs=merged_lps,
        num_thinking_tokens=count_thinking_tokens(merged_text, total),
        num_total_tokens=total,
        stop_reason=chunk.stop_reason,
        latency_sec=prefix.latency_sec + chunk.latency_sec,
    )


def _score_rollout(
    rollout: RolloutOutput,
    dataset: str,
    lambda_weight: float,
) -> Tuple[UncertaintyProfile, VerificationResult]:
    """Compute uncertainty profile and runtime verification for one rollout."""
    ans_slice = find_answer_token_slice(rollout.num_total_tokens, rollout.num_thinking_tokens)
    profile = aggregate_trace_uncertainty(rollout.top_logprobs, ans_slice, lambda_weight)
    verif = verify_trace(rollout.text, dataset=dataset)
    return (profile, verif)


def run_initial_guarded_pass(
    engine: Any,
    prompt: str,
    dataset: str,
    cfg: ExperimentConfig,
) -> Tuple[RolloutOutput, UncertaintyProfile, VerificationResult, int, bool]:
    """Run K=1 CoT in bounded chunks with intra-trajectory early stopping."""
    prefix: Optional[RolloutOutput] = None
    verif_calls = 0
    stopped_early = False
    while prefix is None or prefix.num_total_tokens < cfg.model.max_new_tokens:
        cur_prompt = prompt if prefix is None else prompt + prefix.text
        rem = cfg.model.max_new_tokens - (0 if prefix is None else prefix.num_total_tokens)
        step = min(cfg.thresholds.intra_check_step, rem)
        chunk = generate_single_chunk(
            engine, cur_prompt, step, cfg.model.temperature, cfg.model.top_p, cfg.thresholds.top_m_logprobs
        )
        prefix = _merge_rollouts(prefix, chunk)
        profile, verif = _score_rollout(prefix, dataset, cfg.thresholds.lambda_weight)
        verif_calls += 1
        if should_stop_intra_trajectory(profile, verif, cfg.thresholds):
            stopped_early = True
            break
        if chunk.stop_reason == "stop":
            break
    return (prefix, profile, verif, verif_calls, stopped_early)


def _expand_progressive_tiers(
    engine: Any,
    prompt: str,
    problem: MathProblem,
    tiers: Tuple[int, ...],
    answers: List[Optional[str]],
    entropies: List[float],
    weights: List[float],
    cfg: ExperimentConfig,
) -> Tuple[Optional[str], int, int, int]:
    """Sample additional parallel paths tier by tier until margin >= gamma."""
    total_tokens = 0
    think_tokens = 0
    verif_calls = 0
    winner: Optional[str] = answers[0]
    for target_k in tiers:
        need = target_k - len(answers)
        if need > 0:
            batch = generate_batch_rollouts(
                engine, prompt, need, cfg.model.max_new_tokens,
                cfg.model.temperature, cfg.model.top_p, cfg.thresholds.top_m_logprobs,
            )
            for out in batch:
                prof, verif = _score_rollout(out, problem.dataset, cfg.thresholds.lambda_weight)
                answers.append(verif.extracted_answer)
                entropies.append(prof.mean_trace_entropy)
                weights.append(prof.vote_weight if verif.is_valid else 0.0)
                total_tokens += out.num_total_tokens
                think_tokens += out.num_thinking_tokens
                verif_calls += 1
        winner, margin = weighted_majority_vote(answers, weights)
        if margin >= cfg.thresholds.gamma_consensus:
            break
    return (winner, total_tokens, think_tokens, verif_calls)


def solve_adaptive(
    engine: Any,
    problem: MathProblem,
    cfg: ExperimentConfig,
) -> ControllerDecision:
    """Solve one problem with the proposed two-level adaptive controller."""
    prompt = format_problem_prompt(problem)
    rollout, prof, verif, v_calls, intra_stopped = run_initial_guarded_pass(
        engine, prompt, problem.dataset, cfg
    )
    route, tiers = decide_target_tier_cap(prof.mean_trace_entropy, verif.is_valid, cfg)
    if intra_stopped and route == "early_exit":
        route = "intra_early_exit"
    answers: List[Optional[str]] = [verif.extracted_answer]
    entropies: List[float] = [prof.mean_trace_entropy]
    weights: List[float] = [prof.vote_weight if verif.is_valid else 0.0]
    total_tok, think_tok = rollout.num_total_tokens, rollout.num_thinking_tokens
    final_ans = verif.extracted_answer
    if tiers[-1] > 1:
        final_ans, add_tok, add_think, add_v = _expand_progressive_tiers(
            engine, prompt, problem, tiers, answers, entropies, weights, cfg
        )
        total_tok += add_tok
        think_tok += add_think
        v_calls += add_v
    return ControllerDecision(
        problem_id=problem.problem_id, dataset=problem.dataset, level=problem.level,
        method="adaptive_proposed", route=route, final_answer=final_ans,
        ground_truth=problem.ground_truth, num_samples=len(answers),
        total_tokens=total_tok, thinking_tokens=think_tok, verifier_calls=v_calls,
        initial_entropy=prof.mean_trace_entropy, initial_answer=verif.extracted_answer,
        sample_answers=tuple(answers), sample_entropies=tuple(entropies),
    )
