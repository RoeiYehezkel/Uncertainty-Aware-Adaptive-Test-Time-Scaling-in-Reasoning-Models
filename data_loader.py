"""Dataset loading and zero-leakage calibration/test splitting."""

from dataclasses import dataclass
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Set

from datasets import load_dataset

from config import ExperimentConfig


@dataclass(frozen=True)
class MathProblem:
    """Immutable representation of a single math benchmark problem."""

    problem_id: str
    dataset: str
    question: str
    ground_truth: str
    level: Optional[int]
    split: str


def normalize_question_text(text: str) -> str:
    """Normalize whitespace and casing for reliable overlap detection."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_gsm8k_answer(raw_answer: str) -> str:
    """Extract the numeric final answer following GSM8K's '####' delimiter."""
    if "####" in raw_answer:
        return raw_answer.split("####")[-1].strip().replace(",", "")
    return raw_answer.strip()


def _parse_math_level(raw_level: Any) -> Optional[int]:
    """Parse MATH difficulty labels like 'Level 3' or 3 into an integer."""
    if isinstance(raw_level, int):
        return raw_level
    if isinstance(raw_level, str):
        match = re.search(r"([1-5])", raw_level)
        return int(match.group(1)) if match else None
    return None


def _convert_gsm8k_rows(
    rows: Sequence[Dict[str, Any]],
    split_label: str,
) -> List[MathProblem]:
    """Convert raw GSM8K dataset rows into MathProblem objects."""
    problems: List[MathProblem] = []
    for idx, row in enumerate(rows):
        answer = _extract_gsm8k_answer(str(row["answer"]))
        problems.append(
            MathProblem(
                problem_id=f"gsm8k_{split_label}_{idx}",
                dataset="gsm8k",
                question=str(row["question"]).strip(),
                ground_truth=answer,
                level=None,
                split=split_label,
            )
        )
    return problems


def _convert_math_rows(
    rows: Sequence[Dict[str, Any]],
    split_label: str,
) -> List[MathProblem]:
    """Convert raw MATH / MATH-500 rows into MathProblem objects."""
    problems: List[MathProblem] = []
    for idx, row in enumerate(rows):
        text = str(row.get("problem", row.get("question", ""))).strip()
        truth = str(row.get("answer", row.get("solution", ""))).strip()
        level = _parse_math_level(row.get("level"))
        pid = str(row.get("unique_id", f"math_{split_label}_{idx}"))
        problems.append(
            MathProblem(
                problem_id=pid,
                dataset="math",
                question=text,
                ground_truth=truth,
                level=level,
                split=split_label,
            )
        )
    return problems


def load_gsm8k_split(split: str) -> List[MathProblem]:
    """Load a real GSM8K split ('train' or 'test') from Hugging Face Hub."""
    rows = load_dataset("openai/gsm8k", "main", split=split)
    return _convert_gsm8k_rows(rows, split)


def load_math500_test() -> List[MathProblem]:
    """Load the 500-problem MATH-500 test split from Hugging Face Hub."""
    rows = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return _convert_math_rows(rows, "test")


def load_math_train_pool() -> List[MathProblem]:
    """Load the MATH training pool from Hugging Face Hub for calibration."""
    rows = load_dataset("SevenAIGmbH/MATH-lighteval", split="train")
    return _convert_math_rows(rows, "train")

def _sample_math_level(
    pool: Sequence[MathProblem],
    test_questions: Set[str],
    level: int,
    count: int,
    rng: random.Random,
) -> List[MathProblem]:
    """Sample `count` disjoint MATH problems matching a single difficulty level."""
    candidates = [
        p
        for p in pool
        if p.level == level and normalize_question_text(p.question) not in test_questions
    ]
    if len(candidates) < count:
        raise ValueError(f"Insufficient disjoint MATH problems for level {level}.")
    return [
        MathProblem(p.problem_id, p.dataset, p.question, p.ground_truth, p.level, "calibration")
        for p in rng.sample(candidates, count)
    ]


def sample_disjoint_calibration(
    gsm8k_train: Sequence[MathProblem],
    math_train: Sequence[MathProblem],
    test_questions: Set[str],
    cal_gsm8k_size: int,
    cal_math_per_level: int,
    levels: Sequence[int],
    seed: int,
) -> List[MathProblem]:
    """Sample a stratified calibration set guaranteed disjoint from test data."""
    rng = random.Random(seed)
    gsm_pool = [
        p for p in gsm8k_train if normalize_question_text(p.question) not in test_questions
    ]
    if len(gsm_pool) < cal_gsm8k_size:
        raise ValueError("Insufficient disjoint GSM8K train problems.")
    selected = [
        MathProblem(p.problem_id, p.dataset, p.question, p.ground_truth, p.level, "calibration")
        for p in rng.sample(gsm_pool, cal_gsm8k_size)
    ]
    for lvl in levels:
        selected.extend(
            _sample_math_level(math_train, test_questions, lvl, cal_math_per_level, rng)
        )
    return selected


def verify_no_leakage(
    cal_set: Sequence[MathProblem],
    test_set: Sequence[MathProblem],
) -> None:
    """Assert zero normalized question overlap between calibration and test."""
    cal_norm = {normalize_question_text(p.question) for p in cal_set}
    test_norm = {normalize_question_text(p.question) for p in test_set}
    overlap = cal_norm & test_norm
    if overlap:
        raise AssertionError(f"Data leakage detected: {len(overlap)} overlapping problems.")


def prepare_all_splits(cfg: ExperimentConfig) -> Dict[str, List[MathProblem]]:
    """Load real Hugging Face datasets and return verified disjoint splits."""
    gsm_test = load_gsm8k_split("test")
    math_test = load_math500_test()
    gsm_train = load_gsm8k_split("train")
    math_train = load_math_train_pool()
    test_norm = {normalize_question_text(p.question) for p in gsm_test + math_test}
    cal = sample_disjoint_calibration(
        gsm_train,
        math_train,
        test_norm,
        cfg.data.cal_gsm8k_size,
        cfg.data.cal_math_per_level,
        cfg.data.math_levels,
        cfg.data.seed,
    )
    verify_no_leakage(cal, gsm_test + math_test)
    return {"calibration": cal, "gsm8k_test": gsm_test, "math500_test": math_test}
