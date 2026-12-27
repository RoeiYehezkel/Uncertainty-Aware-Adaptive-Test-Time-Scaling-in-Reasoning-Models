# Uncertainty-Aware Adaptive Test-Time Scaling in Reasoning Models

A lightweight, PRM-free adaptive inference framework for compact RLVR reasoning models (**Qwen3-4B** and **DeepSeek-R1-Distill-Qwen-1.5B**) that uses token-level predictive entropy and deterministic verification signals to curb both **intra-trajectory overthinking** and **inter-trajectory over-sampling**.

**Author:** Roei Yehezkel (213138787)

---

## Research Overview

Modern reasoning models improve mathematical accuracy through step-by-step chains of thought (CoT) and multi-path sampling, but fixed test-time compute wastes resources in two distinct ways:
1. **Intra-trajectory overthinking** — single reasoning traces become needlessly long and can degrade accuracy.
2. **Inter-trajectory over-sampling** — fixed multi-path methods run the same number of parallel rollouts on easy and hard queries alike.

**Central Question:** *Can a model's own uncertainty guide how much computation it spends at test time — curbing both overly long single traces and unnecessary parallel attempts — to cut inference cost without sacrificing accuracy?*

Beyond overall Pareto efficiency, this project explicitly tests whether initial uncertainty ($\bar{H}$) actually predicts the marginal benefit of extra computation ($\Delta\text{Acc} = \texttt{cons@k} - \texttt{pass@1}$), separating **recoverable uncertainty** from **unrecoverable capacity limits**.

---

## Two-Level Adaptive Controller

For each generated token $t$, the controller computes predictive entropy $H_t = -\sum_v p_t(v)\log p_t(v)$ from top-$m$ log-probabilities ($m = 20$) alongside the top-2 log-probability margin $\Delta_t$:

- **Intra-trajectory early stopping:** Checked every 256 thinking tokens (or at candidate answer cues). Generation stops early when a syntactically valid answer appears with low local entropy ($\bar{H}_{\text{ans}} \le \tau_{\text{intra}}$) and high margin.
- **Inter-trajectory routing gate:** After the initial $K=1$ pass, if mean trace entropy satisfies $\bar{H} \le \tau$ and lightweight PRM-free verification passes (`Math-Verify`/`SymPy` parsing + intermediate-to-final numeric consistency), the controller exits immediately. Failed checks override low entropy.
- **Progressive parallel sampling:** Uncertain queries scale progressively across tiers (`sampling_tiers = (4, 8)` in the active configuration, optionally extendable to `16` based on $\tau_{\text{high}}$), aggregated via confidence-weighted voting ($\exp(-\lambda \bar{H}_i)$) with early stopping between tiers once the leading answer clears consensus-weight margin $\gamma$.

All thresholds $(\tau_{\text{intra}}, \tau, \tau_{\text{high}}, \gamma)$ are tuned strictly on a **disjoint 200-problem calibration set** (100 GSM8K train, 100 MATH train outside MATH-500, stratified 20 per level 1–5), never on the evaluation sets.

---

## Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Models** | `Qwen/Qwen3-4B` (`qwen3-4b`), `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (`r1-distill-1.5b`) |
| **Test Datasets** | `openai/gsm8k` (1,319 test problems), `HuggingFaceH4/MATH-500` (500 test problems, Levels 1–5) |
| **Calibration Set** | 200 disjoint problems (`openai/gsm8k` train: 100; `SevenAIGmbH/MATH-lighteval` train outside MATH-500: 100, stratified) |
| **Fixed-Budget Baselines** | Length-Capped CoT (512, 1024, 2048 tokens), Single-pass CoT ($K=1$), Fixed-$k$ Self-Consistency (`cons@k`, active default $k \in \{4,8\}$) |
| **Adaptive Baselines** | **CISC** (Findings of ACL 2025), **ReASC** (Findings of ACL 2026), **CASE** (Findings of EMNLP 2026) |
| **Metrics** | `pass@1`, `cons@k`, $\Delta\text{Acc} = \texttt{cons@k} - \texttt{pass@1}$, Theoretical FLOPs ($F_{\text{theo}}$), Compute Intensity ($S_{\text{CI}}$, $\alpha=0.1, \kappa=10^6$), average thinking tokens |

### Hardware & Runtime
- **Tested baseline environment:** Google Colab NVIDIA **L4** (`24 GB` VRAM) running `vLLM` with `dtype=torch.bfloat16` and `max_model_len=5120`.
- **Faster execution:** NVIDIA **A100** (`40/80 GB`) or **G4** (`96 GB`) GPUs are recommended for adaptive baselines (`reasc`, `case`) and full held-out test evaluations.
- **Fallback:** Quantized/Hugging Face `Transformers` fallback via `bitsandbytes` is supported for smaller GPUs or hardware without `bfloat16` (e.g., Tesla T4).

---

## Modular Repository Architecture

Each pipeline stage is implemented as a standalone `.py` module (designed for Google Colab via `%%writefile <filename>.py`), following **PEP 8**, **PEP 257** docstrings, and **PEP 484** type hints with $\le 30$ lines of pure code per function. All production loaders pull directly from Hugging Face Hub with no mock hooks.

| # | File | Single Responsibility |
| :-: | :--- | :--- |
| 1 | `config.py` | Frozen dataclasses for models, thresholds, FLOP constants, seeds, active `sampling_tiers`, and output paths |
| 2 | `data_loader.py` | Loads `openai/gsm8k`, `HuggingFaceH4/MATH-500`, and `SevenAIGmbH/MATH-lighteval` with zero-leakage assertions |
| 3 | `inference_engine.py` | `vLLM` / `Transformers` rollouts (`generate_multi_prompt_rollouts()`), top-20 log-probs, and `psutil`/`pynvml` telemetry |
| 4 | `uncertainty_metrics.py` | Token entropy $H_t$, top-2 margin $\Delta_t$, aggregated $\bar{H}$, $\bar{H}_{\text{ans}}$, $\bar{\Delta}_{\text{ans}}$, and vote weights |
| 5 | `verification.py` | Regex answer extraction, `Math-Verify`/`SymPy` parsing, numeric consistency, and exact grading |
| 6 | `adaptive_controller.py` | Proposed two-level controller (intra-trajectory stopping, inter-trajectory gating, progressive `sampling_tiers`) |
| 7 | `baselines.py` | Fixed-budget baselines, shared rollout pool (`pool@k`) for `fixed_cons@k`/`cisc@k`, and round/tier-batched `reasc` & `case` |
| 8 | `calibration.py` | Threshold tuning, Pareto sweeps, and upper uncertainty ceiling tests on the disjoint calibration split |
| 9 | `evaluation_metrics.py` | `pass@1`, `cons@k`, $\Delta\text{Acc}$, $F_{\text{theo}}$, $S_{\text{CI}}$, and difficulty/uncertainty breakdowns |
| 10 | `analysis_and_plots.py` | Accuracy–$S_{\text{CI}}$ Pareto plots, entropy histograms, $\Delta\text{Acc}$ curves, and failure-mode CSV audits |
| 11 | `main.py` | End-to-end runner with `tqdm` progress bars, lightest-to-heaviest ordering, per-method CSV checkpointing, and `resume=True` |

---

## Installation

```bash
pip install torch transformers datasets vllm sympy math-verify \
            bitsandbytes psutil nvidia-ml-py numpy pandas matplotlib seaborn tqdm
```

---

## Workflow & Resumable Execution

1. Configure models, paths, `sampling_tiers`, and constants in `config.py`.
2. Load disjoint calibration and test splits via `data_loader.py` (automatically asserts zero overlap between calibration and test sets).
3. Run pilot baselines on the 200-problem `calibration` split through `main.py` in lightest-to-heaviest order:
   - `len_cap_{512, 1024, 2048}` → `fixed_cot_k1` → shared rollout pool for `fixed_cons@{k}` & `cisc@{k}` → batched `reasc` → batched `case` → `adaptive_proposed`
4. Tune routing thresholds $(\tau_{\text{intra}}, \tau, \tau_{\text{high}}, \gamma)$ on the calibration split using `calibration.py`.
5. Run full held-out evaluations on **GSM8K** (`1,319`) and **MATH-500** (`500`) across both models via `main.py`.
6. Generate Pareto plots, uncertainty-bin $\Delta\text{Acc}$ curves, and failure-mode audit CSVs with `analysis_and_plots.py`.

### Checkpointing & Outputs
- `outputs/results_all_models.csv`: shared cross-model results table updated immediately after **each** completed method.
- Re-running `main.py` with `resume=True` automatically skips completed `(model_alias, split, method)` rows, making multi-session Colab runs safe against timeouts or runtime switches.
- Additional artifacts saved under `outputs/` include calibration reports, Pareto/entropy plots, and failure-mode audit CSVs.

---

## Status & Preliminary Pilot Results

- **Implementation:** All 11 modules are complete and verified (**37/37 unit tests passing** in Google Colab), including shared rollout pooling and round/tier-batched `reasc` and `case` (preserving identical stopping rules).
- **Preliminary Results (`Qwen3-4B | calibration`, $n = 200$):**

| Method | Accuracy | `pass@1` | Avg Tokens | $S_{\text{CI}}$ | $F_{\text{theo}}$ | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `len_cap_512` | 0.355 | 0.355 | 505.4 | 0.0006 | *pending backfill* | 158.3 |
| `len_cap_1024` | 0.380 | 0.380 | 960.7 | 0.0011 | *pending backfill* | 338.1 |
| `len_cap_2048` | 0.410 | 0.410 | 1,774.3 | 0.0020 | *pending backfill* | 764.0 |
| `fixed_cot_k1` | 0.365 | 0.365 | 3,486.2 | 0.0038 | *pending backfill* | 2,229.2 |
| `fixed_cons@4` | 0.465 | 0.410 | 13,066.0 | 0.0183 | *pending backfill* | 7,922.3 |
| `cisc@4` | 0.440 | 0.395 | 13,236.7 | 0.0185 | *pending backfill* | 7,983.2 |
| `fixed_cons@8` | 0.480 | 0.380 | 26,629.8 | 0.0479 | `1.70e+15` | 12,785.1\* |
| `cisc@8` | 0.480 | 0.380 | 26,629.8 | 0.0479 | `1.70e+15` | 12,785.1\* |
| `reasc` / `case` / `adaptive_proposed` | *in progress* | — | — | — | — | — |

*\*`fixed_cons@8` and `cisc@8` share a single `pool@8` generation pass (12,785.1 s total).*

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
