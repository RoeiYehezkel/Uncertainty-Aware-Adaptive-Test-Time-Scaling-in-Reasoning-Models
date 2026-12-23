# Uncertainty-Aware Adaptive Test-Time Scaling in Reasoning Models

A lightweight, PRM-free adaptive inference framework for compact RLVR reasoning models (**Qwen3-4B** and **DeepSeek-R1-Distill-Qwen-1.5B**) that uses token-level predictive entropy and deterministic verification signals to curb both **intra-trajectory overthinking** and **inter-trajectory over-sampling**.

**Author:** Roei Yehezkel (213138787)

---

## Research Overview

Modern reasoning models improve mathematical accuracy through step-by-step chains of thought (CoT) and multi-path sampling, but fixed test-time compute wastes resources in two distinct ways:
1. **Intra-trajectory overthinking** - single reasoning traces become needlessly long and can degrade accuracy.
2. **Inter-trajectory over-sampling** - fixed multi-path methods run the same number of parallel rollouts on easy and hard queries alike.

**Central Question:** *Can a model's own uncertainty guide how much computation it spends at test time-curbing both overly long single traces and unnecessary parallel attempts-to cut inference cost without sacrificing accuracy?*

Beyond overall Pareto efficiency, this project explicitly tests whether initial uncertainty ($\bar{H}$) actually predicts the marginal benefit of extra computation ($\Delta\text{Acc} = \texttt{cons@k} - \texttt{pass@1}$), separating **recoverable uncertainty** from **unrecoverable capacity limits**.

---

## Two-Level Adaptive Controller

For each generated token $t$, the controller computes predictive entropy $H_t = -\sum_v p_t(v)\log p_t(v)$ from top-$m$ log-probabilities ($m = 20$) alongside the top-2 log-probability margin $\Delta_t$:

- **Intra-trajectory early stopping:** Checked every 256 thinking tokens (or at candidate answer cues). Generation stops early when a syntactically valid answer appears with low local entropy ($\bar{H}_{\text{ans}} \le \tau_{\text{intra}}$) and high margin.
- **Inter-trajectory routing gate:** After the initial $K=1$ pass, if mean trace entropy satisfies $\bar{H} \le \tau$ and lightweight PRM-free verification passes (`Math-Verify`/`SymPy` parsing + intermediate-to-final numeric consistency), the controller exits immediately. Failed checks override low entropy.
- **Progressive parallel sampling:** Uncertain queries scale progressively ($k = 4 \rightarrow 8 \rightarrow 16$ based on $\tau_{\text{high}}$), aggregated via confidence-weighted voting ($\exp(-\lambda \bar{H}_i)$) with early stopping between tiers once the leading answer clears consensus-weight margin $\gamma$.

All thresholds $(\tau_{\text{intra}}, \tau, \tau_{\text{high}}, \gamma)$ are tuned strictly on a **disjoint 200-problem calibration set** (100 GSM8K train, 100 MATH train outside MATH-500), never on the evaluation sets.

---

## Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Models** | `Qwen3-4B`, `DeepSeek-R1-Distill-Qwen-1.5B` |
| **Test Datasets** | GSM8K (1,319 test problems), MATH-500 (500 test problems, Levels 1–5) |
| **Calibration Set** | 200 disjoint problems (100 GSM8K train, 100 MATH train outside MATH-500) |
| **Fixed-Budget Baselines** | Single-pass CoT ($K=1$), Fixed-$k$ Self-Consistency (`cons@k`, $k \in \{4,8,16\}$), Length-Capped CoT (512, 1024, 2048 tokens) |
| **Adaptive Baselines** | **CISC** (Findings of ACL 2025), **ReASC** (Findings of ACL 2026), **CASE** (Findings of EMNLP 2026) |
| **Metrics** | `pass@1`, `cons@k`, $\Delta\text{Acc} = \texttt{cons@k} - \texttt{pass@1}$, Theoretical FLOPs ($F_{\text{theo}}$), Compute Intensity ($S_{\text{CI}}$, $\alpha=0.1, \kappa=10^6$), average thinking tokens |

### Hardware Requirements
- Single GPU with **24–32 GB VRAM** (`FP16`/`BF16`)
- Optional quantized fallback via `bitsandbytes` for smaller GPUs

---

## Modular Repository Architecture

Each pipeline stage is implemented as a standalone `.py` module (designed for Google Colab via `%%writefile <filename>.py`), following **PEP 8**, **PEP 257** docstrings, and **PEP 484** type hints with $\le 30$ lines of pure code per function.

| # | File | Single Responsibility |
| :-: | :--- | :--- |
| 1 | `config.py` | Frozen dataclasses for models, thresholds, FLOP constants, seeds, and output paths |
| 2 | `data_loader.py` | Loads GSM8K, MATH-500, and the disjoint 200-problem calibration set with zero-leakage checks |
| 3 | `inference_engine.py` | Batched rollouts via `vLLM` / `Transformers` (`bitsandbytes` fallback), top-20 log-probs, `psutil`/`pynvml` telemetry |
| 4 | `uncertainty_metrics.py` | Token entropy $H_t$, top-2 margin $\Delta_t$, aggregated $\bar{H}$, $\bar{H}_{\text{ans}}$, $\bar{\Delta}_{\text{ans}}$, and vote weights |
| 5 | `verification.py` | Regex answer extraction, `Math-Verify`/`SymPy` parsing, numeric consistency, and exact grading |
| 6 | `adaptive_controller.py` | Proposed two-level controller (intra-trajectory stopping, inter-trajectory gating, progressive $k \in \{4,8,16\}$) |
| 7 | `baselines.py` | Fixed-budget baselines and adaptive confidence-based baselines (CISC, ReASC, CASE) |
| 8 | `calibration.py` | Threshold tuning, Pareto sweeps, and upper uncertainty ceiling tests on the disjoint calibration split |
| 9 | `evaluation_metrics.py` | `pass@1`, `cons@k`, $\Delta\text{Acc}$, $F_{\text{theo}}$, $S_{\text{CI}}$, and difficulty/uncertainty breakdowns |
| 10 | `analysis_and_plots.py` | Accuracy–$S_{\text{CI}}$ Pareto plots, entropy histograms, $\Delta\text{Acc}$ curves, and failure-mode CSV audits |

---

## Installation

```bash
pip install torch transformers datasets vllm sympy math-verify \
            bitsandbytes psutil nvidia-ml-py numpy pandas matplotlib seaborn tqdm
```

---

## Workflow (Google Colab / Local)

1. Configure models, paths, and constants in `config.py`.
2. Load disjoint calibration and test splits via `data_loader.py` (automatically asserts zero overlap).
3. Run calibration sweeps on the 200-problem split using `calibration.py` to lock $(\tau_{\text{intra}}, \tau, \tau_{\text{high}}, \gamma)$.
4. Execute `adaptive_controller.py` and `baselines.py` on GSM8K and MATH-500 test sets through the shared `inference_engine.py`.
5. Compute hardware-agnostic efficiency metrics ($F_{\text{theo}}$, $S_{\text{CI}}$) and $\Delta\text{Acc}$ bins via `evaluation_metrics.py`.
6. Generate plots and failure-mode audit CSVs with `analysis_and_plots.py`.

---

## Key References

- **DeepSeek-AI (2025).** *DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning.* arXiv:2501.12948v2.
- **Ghosal et al. (2025).** *Does thinking more always help? Mirage of test-time scaling in reasoning models.* arXiv:2506.04210.
- **Bilal et al. (2026).** *What if we allocate test-time compute adaptively?* ICML, PMLR 306.
- **Ding et al. (2026).** *REWIND: Uncertainty-guided trajectory repair for test-time reasoning.* arXiv:2610.19561.
- **Chen et al. (2026).** *The unlearnability phenomenon in RLVR for language models.* ICML, PMLR 306.
- **Taubenfeld et al. (2025).** *Confidence improves self-consistency in LLMs.* Findings of ACL.
- **Kim et al. (2026).** *Reliability-aware adaptive self-consistency for efficient sampling in LLM reasoning.* Findings of ACL.
- **Na et al. (2026).** *Filter by quality, stop by difficulty: Confidence-aware self-consistency with adaptive early stopping.* Findings of EMNLP.
- **Cobbe et al. (2021).** *Training verifiers to solve math word problems.* arXiv:2110.14168.
- **Hendrycks et al. (2021).** *Measuring mathematical problem solving with the MATH dataset.* NeurIPS Datasets and Benchmarks.
- **Lightman et al. (2024).** *Let's verify step by step.* ICLR.
- **Kwon et al. (2023).** *Efficient memory management for large language model serving with PagedAttention.* SOSP.
