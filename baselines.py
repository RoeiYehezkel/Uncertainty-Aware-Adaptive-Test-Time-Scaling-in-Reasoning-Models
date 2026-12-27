"""Fixed-budget and adaptive confidence-based baselines (CISC, ReASC, CASE)."""

from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from adaptive_controller import (
    ControllerDecision,
    _score_rollout,
    format_problem_prompt,
    weighted_majority_vote,
)
from config import ExperimentConfig
from data_loader import MathProblem
from inference_engine import (
    RolloutOutput,
    generate_batch_rollouts,
    generate_multi_prompt_rollouts,
)
from uncertainty_metrics import normalize_within_and_cross_scores


def _pack_decision(
    problem: MathProblem,
    method: str,
    route: str,
    final_answer: Optional[str],
    rollouts: Sequence[RolloutOutput],
    answers: Sequence[Optional[str]],
    entropies: Sequence[float],
    verifier_calls: int,
) -> ControllerDecision:
    """Build a standardized ControllerDecision shared with adaptive_controller."""
    return ControllerDecision(
        problem_id=problem.problem_id,
        dataset=problem.dataset,
        level=problem.level,
        method=method,
        route=route,
        final_answer=final_answer,
        ground_truth=problem.ground_truth,
        num_samples=len(rollouts),
        total_tokens=sum(r.num_total_tokens for r in rollouts),
        thinking_tokens=sum(r.num_thinking_tokens for r in rollouts),
        verifier_calls=verifier_calls,
        initial_entropy=entropies[0] if entropies else 0.0,
        initial_answer=answers[0] if answers else None,
        sample_answers=tuple(answers),
        sample_entropies=tuple(entropies),
    )


def _sample_and_score(
    engine: Any,
    problem: MathProblem,
    n: int,
    max_tokens: int,
    cfg: ExperimentConfig,
) -> Tuple[List[RolloutOutput], List[Optional[str]], List[float], List[float]]:
    """Run `n` batched rollouts and return outputs, answers, entropies, weights."""
    prompt = format_problem_prompt(problem)
    rollouts = generate_batch_rollouts(
        engine, prompt, n, max_tokens,
        cfg.model.temperature, cfg.model.top_p, cfg.thresholds.top_m_logprobs,
    )
    answers: List[Optional[str]] = []
    entropies: List[float] = []
    weights: List[float] = []
    for out in rollouts:
        prof, verif = _score_rollout(out, problem.dataset, cfg.thresholds.lambda_weight)
        answers.append(verif.extracted_answer)
        entropies.append(prof.mean_trace_entropy)
        weights.append(prof.vote_weight)
    return (rollouts, answers, entropies, weights)


def _uniform_majority_vote(answers: Sequence[Optional[str]]) -> Optional[str]:
    """Return the unweighted majority answer, ignoring None entries."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    return Counter(valid).most_common(1)[0][0]


def run_fixed_cot(
    engine: Any,
    problem: MathProblem,
    cfg: ExperimentConfig,
) -> ControllerDecision:
    """Single-pass CoT baseline (K=1, full max_new_tokens budget)."""
    outs, ans, ents, _ = _sample_and_score(engine, problem, 1, cfg.model.max_new_tokens, cfg)
    return _pack_decision(problem, "fixed_cot_k1", "single_pass", ans[0], outs, ans, ents, 1)


def run_length_capped_cot(
    engine: Any,
    problem: MathProblem,
    cap_tokens: int,
    cfg: ExperimentConfig,
) -> ControllerDecision:
    """Length-capped single-pass CoT (512, 1024, or 2048 tokens)."""
    outs, ans, ents, _ = _sample_and_score(engine, problem, 1, cap_tokens, cfg)
    return _pack_decision(problem, f"len_cap_{cap_tokens}", "length_capped", ans[0], outs, ans, ents, 1)


def run_fixed_self_consistency(
    engine: Any,
    problem: MathProblem,
    k: int,
    cfg: ExperimentConfig,
) -> ControllerDecision:
    """Fixed-k uniform Self-Consistency / Majority Voting (cons@k)."""
    outs, ans, ents, _ = _sample_and_score(engine, problem, k, cfg.model.max_new_tokens, cfg)
    winner = _uniform_majority_vote(ans)
    return _pack_decision(problem, f"fixed_cons@{k}", f"uniform_k{k}", winner, outs, ans, ents, k)


def run_cisc_baseline(
    engine: Any,
    problem: MathProblem,
    k: int,
    cfg: ExperimentConfig,
) -> ControllerDecision:
    """CISC baseline (Taubenfeld et al., Findings of ACL 2025): weighted vote."""
    outs, ans, ents, wts = _sample_and_score(engine, problem, k, cfg.model.max_new_tokens, cfg)
    winner, _ = weighted_majority_vote(ans, wts)
    return _pack_decision(problem, f"cisc@{k}", "weighted_vote_no_exit", winner, outs, ans, ents, k)


def _beta_leader_prob(
    answers: Sequence[Optional[str]],
    weights: Sequence[float],
) -> Tuple[Optional[str], float]:
    """Compute Beta(1 + W_win, 1 + W_other) expected reliability of leading answer."""
    totals: Dict[str, float] = defaultdict(float)
    for ans, wt in zip(answers, weights):
        if ans is not None and wt > 0.0:
            totals[ans] += wt
    if not totals:
        return (None, 0.0)
    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
    w_win = ranked[0][1]
    w_tot = sum(totals.values())
    # Posterior mean of Beta(1 + w_win, 1 + w_other) smoothly handles small n.
    return (ranked[0][0], (1.0 + w_win) / (2.0 + w_tot))


def run_reasc_baseline(
    engine: Any,
    problem: MathProblem,
    cfg: ExperimentConfig,
    reliability_target: float = 0.78,
) -> ControllerDecision:
    """ReASC baseline (Kim et al., Findings of ACL 2026): exit + Beta stop."""
    outs, ans, ents, wts = _sample_and_score(engine, problem, 1, cfg.model.max_new_tokens, cfg)
    if ans[0] is not None and ents[0] <= cfg.thresholds.tau:
        return _pack_decision(problem, "reasc", "stage1_exit", ans[0], outs, ans, ents, 1)
    max_k = cfg.compute.sampling_tiers[-1]
    winner = ans[0]
    while len(outs) < max_k:
        o2, a2, e2, w2 = _sample_and_score(engine, problem, 1, cfg.model.max_new_tokens, cfg)
        outs.extend(o2)
        ans.extend(a2)
        ents.extend(e2)
        wts.extend(w2)
        winner, prob = _beta_leader_prob(ans, wts)
        if prob >= reliability_target:
            return _pack_decision(problem, "reasc", "stage2_beta_stop", winner, outs, ans, ents, len(outs))
    return _pack_decision(problem, "reasc", "stage2_max_k", winner, outs, ans, ents, len(outs))


def run_case_baseline(
    engine: Any,
    problem: MathProblem,
    cfg: ExperimentConfig,
    ref_mean: float = -0.45,
    ref_std: float = 0.25,
    keep_z: float = -0.5,
) -> ControllerDecision:
    """CASE baseline (Na et al., Findings of EMNLP 2026): two-scale filtering."""
    max_k = cfg.compute.sampling_tiers[-1]
    outs: List[RolloutOutput] = []
    ans: List[Optional[str]] = []
    ents: List[float] = []
    wts: List[float] = []
    winner: Optional[str] = None
    for target_k in cfg.compute.sampling_tiers:
        need = target_k - len(outs)
        if need > 0:
            o2, a2, e2, w2 = _sample_and_score(engine, problem, need, cfg.model.max_new_tokens, cfg)
            outs.extend(o2)
            ans.extend(a2)
            ents.extend(e2)
            wts.extend(w2)
        # Higher negative entropy means higher confidence.
        z_scores = normalize_within_and_cross_scores([-e for e in ents], ref_mean, ref_std)
        kept = [(a, w) for a, w, z in zip(ans, wts, z_scores) if z >= keep_z]
        if not kept:
            kept = list(zip(ans, wts))
        winner, margin = weighted_majority_vote([p[0] for p in kept], [p[1] for p in kept])
        if margin >= cfg.thresholds.gamma_consensus:
            return _pack_decision(problem, "case", f"case_stop_k{len(outs)}", winner, outs, ans, ents, len(outs))
    return _pack_decision(problem, "case", f"case_max_k{max_k}", winner, outs, ans, ents, len(outs))


def _score_rollout_list(
    rollouts: Sequence[RolloutOutput],
    dataset: str,
    lambda_weight: float,
) -> Tuple[List[Optional[str]], List[float], List[float]]:
    """Score a sequence of rollouts into answers, entropies, and vote weights."""
    answers: List[Optional[str]] = []
    entropies: List[float] = []
    weights: List[float] = []
    for out in rollouts:
        prof, verif = _score_rollout(out, dataset, lambda_weight)
        answers.append(verif.extracted_answer)
        entropies.append(prof.mean_trace_entropy)
        weights.append(prof.vote_weight)
    return (answers, entropies, weights)


def _run_batched_fixed(
    engine: Any,
    problems: Sequence[MathProblem],
    n: int,
    max_tokens: int,
    cfg: ExperimentConfig,
    batch_size: int,
    builder: Callable[[MathProblem, List[RolloutOutput], List[Optional[str]], List[float], List[float]], ControllerDecision],
    progress_bar: Optional[Any] = None,
) -> List[ControllerDecision]:
    """Run a fixed-budget method over problems in multi-prompt vLLM batches."""
    decisions: List[ControllerDecision] = []
    step = max(1, batch_size)
    for start in range(0, len(problems), step):
        chunk = problems[start : start + step]
        prompts = [format_problem_prompt(p) for p in chunk]
        batch_outs = generate_multi_prompt_rollouts(
            engine, prompts, n, max_tokens,
            cfg.model.temperature, cfg.model.top_p, cfg.thresholds.top_m_logprobs,
        )
        for prob, outs in zip(chunk, batch_outs):
            ans, ents, wts = _score_rollout_list(outs, prob.dataset, cfg.thresholds.lambda_weight)
            decisions.append(builder(prob, outs, ans, ents, wts))
        if progress_bar is not None:
            progress_bar.update(len(chunk))
    return decisions


def run_batched_length_capped_cot(
    engine: Any,
    problems: Sequence[MathProblem],
    cap_tokens: int,
    cfg: ExperimentConfig,
    batch_size: int = 32,
    progress_bar: Optional[Any] = None,
) -> List[ControllerDecision]:
    """Batched length-capped single-pass CoT across multiple problems."""
    def _build(p: MathProblem, o: List[RolloutOutput], a: List[Optional[str]], e: List[float], _w: List[float]) -> ControllerDecision:
        return _pack_decision(p, f"len_cap_{cap_tokens}", "length_capped", a[0], o, a, e, 1)

    return _run_batched_fixed(engine, problems, 1, cap_tokens, cfg, batch_size, _build, progress_bar)


def run_batched_fixed_cot(
    engine: Any,
    problems: Sequence[MathProblem],
    cfg: ExperimentConfig,
    batch_size: int = 32,
    progress_bar: Optional[Any] = None,
) -> List[ControllerDecision]:
    """Batched single-pass CoT baseline (K=1, full max_new_tokens budget)."""
    def _build(p: MathProblem, o: List[RolloutOutput], a: List[Optional[str]], e: List[float], _w: List[float]) -> ControllerDecision:
        return _pack_decision(p, "fixed_cot_k1", "single_pass", a[0], o, a, e, 1)

    return _run_batched_fixed(engine, problems, 1, cfg.model.max_new_tokens, cfg, batch_size, _build, progress_bar)


def run_batched_fixed_sc(
    engine: Any,
    problems: Sequence[MathProblem],
    k: int,
    cfg: ExperimentConfig,
    batch_size: int = 8,
    progress_bar: Optional[Any] = None,
) -> List[ControllerDecision]:
    """Batched uniform Self-Consistency / Majority Voting (cons@k)."""
    def _build(p: MathProblem, o: List[RolloutOutput], a: List[Optional[str]], e: List[float], _w: List[float]) -> ControllerDecision:
        return _pack_decision(p, f"fixed_cons@{k}", f"uniform_k{k}", _uniform_majority_vote(a), o, a, e, k)

    return _run_batched_fixed(engine, problems, k, cfg.model.max_new_tokens, cfg, batch_size, _build, progress_bar)


def run_batched_cisc(
    engine: Any,
    problems: Sequence[MathProblem],
    k: int,
    cfg: ExperimentConfig,
    batch_size: int = 8,
    progress_bar: Optional[Any] = None,
) -> List[ControllerDecision]:
    """Batched CISC baseline (weighted majority vote without early exit)."""
    def _build(p: MathProblem, o: List[RolloutOutput], a: List[Optional[str]], e: List[float], w: List[float]) -> ControllerDecision:
        winner, _ = weighted_majority_vote(a, w)
        return _pack_decision(p, f"cisc@{k}", "weighted_vote_no_exit", winner, o, a, e, k)

    return _run_batched_fixed(engine, problems, k, cfg.model.max_new_tokens, cfg, batch_size, _build, progress_bar)


def _pack_pool_tier_decisions(
    prob: MathProblem,
    outs: Sequence[RolloutOutput],
    ans: Sequence[Optional[str]],
    ents: Sequence[float],
    wts: Sequence[float],
    k: int,
) -> Tuple[ControllerDecision, ControllerDecision]:
    """Build fixed_cons@k and cisc@k decisions from the first k pooled rollouts."""
    o_k, a_k, e_k, w_k = outs[:k], ans[:k], ents[:k], wts[:k]
    cons_win = _uniform_majority_vote(a_k)
    cisc_win, _ = weighted_majority_vote(a_k, w_k)
    d_cons = _pack_decision(prob, f"fixed_cons@{k}", f"uniform_k{k}", cons_win, o_k, a_k, e_k, k)
    d_cisc = _pack_decision(prob, f"cisc@{k}", "weighted_vote_no_exit", cisc_win, o_k, a_k, e_k, k)
    return (d_cons, d_cisc)


def run_shared_pool_cons_and_cisc(
    engine: Any,
    problems: Sequence[MathProblem],
    tiers: Sequence[int],
    cfg: ExperimentConfig,
    batch_size: int = 1,
    progress_bar: Optional[Any] = None,
) -> Dict[str, List[ControllerDecision]]:
    """Sample max(tiers) rollouts once per problem and derive cons@k and cisc@k."""
    sorted_tiers = sorted(set(tiers))
    max_k = sorted_tiers[-1]
    results: Dict[str, List[ControllerDecision]] = {
        n: [] for k in sorted_tiers for n in (f"fixed_cons@{k}", f"cisc@{k}")
    }
    step = max(1, batch_size)
    for start in range(0, len(problems), step):
        chunk = problems[start : start + step]
        prompts = [format_problem_prompt(p) for p in chunk]
        batch_outs = generate_multi_prompt_rollouts(
            engine, prompts, max_k, cfg.model.max_new_tokens,
            cfg.model.temperature, cfg.model.top_p, cfg.thresholds.top_m_logprobs,
        )
        for prob, outs in zip(chunk, batch_outs):
            ans, ents, wts = _score_rollout_list(outs, prob.dataset, cfg.thresholds.lambda_weight)
            for k in sorted_tiers:
                d_cons, d_cisc = _pack_pool_tier_decisions(prob, outs, ans, ents, wts, k)
                results[f"fixed_cons@{k}"].append(d_cons)
                results[f"cisc@{k}"].append(d_cisc)
        if progress_bar is not None:
            progress_bar.update(len(chunk))
    return results
