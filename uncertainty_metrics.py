"""Token-level predictive entropy, margins, and confidence aggregation."""

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class UncertaintyProfile:
    """Immutable uncertainty summary for a single reasoning rollout or chunk."""

    token_entropies: Tuple[float, ...]
    token_margins: Tuple[float, ...]
    mean_trace_entropy: float
    answer_entropy: float
    mean_answer_margin: float
    vote_weight: float


def compute_token_entropy(logprobs: Sequence[float]) -> float:
    """Compute predictive Shannon entropy from top-m candidate log-probabilities.

    Args:
        logprobs: Descending top-m log-probabilities for a single token step.

    Returns:
        Non-negative predictive entropy H_t = -sum p_t(v) log p_t(v) in nats.
    """
    if not logprobs:
        return 0.0
    # Subtract max logprob before exp() to prevent numerical underflow/overflow.
    max_lp = max(logprobs)
    exps = [math.exp(lp - max_lp) for lp in logprobs]
    total = sum(exps)
    if total <= 0.0:
        return 0.0
    probs = [val / total for val in exps]
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def compute_top2_margin(logprobs: Sequence[float]) -> float:
    """Compute the top-2 log-probability margin Delta_t for one token step.

    Args:
        logprobs: Candidate log-probabilities (does not need to be pre-sorted).

    Returns:
        Non-negative gap log p_(1) - log p_(2), or 0.0 if fewer than 2 entries.
    """
    if len(logprobs) < 2:
        return 0.0
    top_two = sorted(logprobs, reverse=True)[:2]
    return max(0.0, float(top_two[0] - top_two[1]))


def find_answer_token_slice(
    total_tokens: int,
    thinking_tokens: int,
    fallback_tail: int = 32,
) -> slice:
    """Select the token index slice corresponding to the candidate final answer.

    Args:
        total_tokens: Total number of generated tokens in the rollout.
        thinking_tokens: Token count inside '<think>...</think>' if present.
        fallback_tail: Tail window size used when no post-think span exists.

    Returns:
        Python slice covering the candidate answer tokens.
    """
    if total_tokens <= 0:
        return slice(0, 0)
    if 0 < thinking_tokens < total_tokens:
        return slice(thinking_tokens, total_tokens)
    start = max(0, total_tokens - fallback_tail)
    return slice(start, total_tokens)


def _safe_mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of values, or 0.0 for an empty sequence."""
    return float(sum(values) / len(values)) if values else 0.0


def compute_vote_weight(mean_entropy: float, lambda_weight: float) -> float:
    """Compute confidence-based voting weight exp(-lambda * H_bar).

    Args:
        mean_entropy: Trajectory mean predictive entropy H_bar.
        lambda_weight: Exponential sharpness hyperparameter lambda >= 0.

    Returns:
        Strictly positive voting weight in (0, 1] for non-negative entropy.
    """
    exponent = -max(0.0, lambda_weight) * max(0.0, mean_entropy)
    return math.exp(exponent)


def aggregate_trace_uncertainty(
    top_logprobs: Sequence[Sequence[float]],
    ans_slice: slice,
    lambda_weight: float = 1.0,
) -> UncertaintyProfile:
    """Aggregate per-token entropy and margin statistics for a rollout.

    Args:
        top_logprobs: Sequence of per-token top-m log-probability tuples.
        ans_slice: Slice marking candidate final-answer tokens.
        lambda_weight: Sharpness factor for confidence-weighted voting.

    Returns:
        Populated immutable UncertaintyProfile instance.
    """
    entropies = tuple(compute_token_entropy(step) for step in top_logprobs)
    margins = tuple(compute_top2_margin(step) for step in top_logprobs)
    mean_h = _safe_mean(entropies)
    ans_h = _safe_mean(entropies[ans_slice])
    ans_m = _safe_mean(margins[ans_slice])
    weight = compute_vote_weight(mean_h, lambda_weight)
    return UncertaintyProfile(
        token_entropies=entropies,
        token_margins=margins,
        mean_trace_entropy=mean_h,
        answer_entropy=ans_h,
        mean_answer_margin=ans_m,
        vote_weight=weight,
    )


def normalize_within_and_cross_scores(
    scores: Sequence[float],
    ref_mean: float,
    ref_std: float,
) -> List[float]:
    """Normalize confidence scores at within-problem and cross-problem scales.

    Used by the CASE baseline (Na et al., Findings of EMNLP 2026) to compare
    trajectories both relative to peers and against calibration difficulty.

    Args:
        scores: Raw path confidence scores for a single problem.
        ref_mean: Cross-problem mean confidence estimated on calibration data.
        ref_std: Cross-problem standard deviation (> 0 fallback handled safely).

    Returns:
        List of z-normalized cross-problem-adjusted confidence scores.
    """
    if not scores:
        return []
    safe_std = ref_std if ref_std > 1e-8 else 1.0
    local_mean = _safe_mean(scores)
    return [((s - local_mean) + (s - ref_mean)) / (2.0 * safe_std) for s in scores]
