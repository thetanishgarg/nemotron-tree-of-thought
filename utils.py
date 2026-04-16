"""
Shared utilities for the Tree-of-Thought reasoning engine.

Provides prompt formatting, answer extraction, logging, timing,
and reproducibility helpers used across all modules.
"""

import logging
import random
import re
import time
from contextlib import contextmanager
from typing import Optional

import numpy as np


# ── Answer Extraction ──────────────────────────────────────────────────

_BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract the content inside the last \\boxed{...} in `text`.

    Handles nested braces one level deep (e.g., \\boxed{\\frac{1}{2}}).
    Returns None if no \\boxed{} is found.
    """
    matches = _BOXED_PATTERN.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


# ── Prompt Formatting ──────────────────────────────────────────────────

def format_problem_prompt(problem: str) -> str:
    """Wrap a raw problem statement into the standard prompt template."""
    return (
        "You are a world-class reasoning expert. "
        "Solve the following problem step by step.\n\n"
        f"**Problem:**\n{problem}\n\n"
        "Show your work clearly and put your final answer inside \\boxed{}."
    )


def format_step_generation_prompt(
    problem: str,
    reasoning_so_far: str,
    depth: int,
    max_depth: int,
) -> str:
    """Build the prompt for generating the next reasoning step.

    At non-terminal depths, the model is instructed to produce ONE
    reasoning step. At terminal depth, it is asked for the final answer.
    """
    is_terminal = depth >= max_depth

    if is_terminal:
        instruction = (
            "Based on your reasoning so far, provide your FINAL answer. "
            "Put your answer inside \\boxed{}."
        )
    else:
        instruction = (
            "Provide the NEXT single reasoning step. "
            "Do NOT jump to the final answer yet. "
            "Focus on one logical deduction or computation at a time."
        )

    parts = [
        "You are a world-class reasoning expert working through a problem step by step.\n",
        f"**Problem:**\n{problem}\n",
    ]

    if reasoning_so_far.strip():
        parts.append(f"**Reasoning so far:**\n{reasoning_so_far}\n")

    parts.append(f"**Instruction:** {instruction}")

    return "\n".join(parts)


def format_scoring_prompt(
    problem: str,
    reasoning_path: str,
    current_step: str,
) -> str:
    """Build the prompt for multi-factor LLM scoring.

    Asks the model to evaluate the current step across three factors
    and return a structured JSON response.
    """
    return (
        "You are a critical reasoning evaluator. Evaluate the following "
        "reasoning step in the context of the problem and prior reasoning.\n\n"
        f"**Problem:**\n{problem}\n\n"
        f"**Prior reasoning:**\n{reasoning_path}\n\n"
        f"**Current step to evaluate:**\n{current_step}\n\n"
        "Rate the current step on three factors (each 1-10):\n"
        "1. **logical_validity**: Does this step follow logically from previous steps?\n"
        "2. **confidence**: How confident are you in the correctness of this step?\n"
        "3. **consistency**: Is this step consistent with all prior reasoning?\n\n"
        "Respond ONLY with a JSON object, no other text:\n"
        '{"logical_validity": <int>, "confidence": <int>, "consistency": <int>}'
    )


def format_synthesis_prompt(
    problem: str,
    candidate_paths: list[str],
) -> str:
    """Build the prompt for final answer synthesis from multiple paths."""
    path_sections = []
    for i, path in enumerate(candidate_paths, 1):
        path_sections.append(f"--- Reasoning Path {i} ---\n{path}")

    paths_text = "\n\n".join(path_sections)

    return (
        "You are a world-class reasoning expert. "
        "Multiple reasoning paths have been explored for the following problem. "
        "Analyze each path, identify the most sound reasoning, "
        "and provide the correct final answer.\n\n"
        f"**Problem:**\n{problem}\n\n"
        f"**Candidate Reasoning Paths:**\n{paths_text}\n\n"
        "After your analysis, provide the final answer inside \\boxed{}."
    )


# ── Logging ────────────────────────────────────────────────────────────

def setup_logging(
    verbose: bool = True,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """Configure and return the package logger.

    Args:
        verbose: If True, set level to DEBUG; otherwise INFO.
        log_file: Optional path to also write logs to a file.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger("tot_engine")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ── Timing ─────────────────────────────────────────────────────────────

class Timer:
    """Simple context-manager timer for profiling code blocks.

    Usage:
        with Timer("beam search") as t:
            result = engine.search(problem)
        print(f"Took {t.elapsed:.2f}s")
    """

    def __init__(self, label: str = ""):
        self.label = label
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        self.elapsed = time.perf_counter() - self._start
        if self.label:
            logger = logging.getLogger("tot_engine")
            logger.debug(f"⏱  {self.label}: {self.elapsed:.3f}s")


# ── Reproducibility ───────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

    # Optional: torch seed if available
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ── Misc Helpers ───────────────────────────────────────────────────────

def truncate_text(text: str, max_chars: int = 200) -> str:
    """Truncate text with ellipsis indicator."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


def count_tokens_approx(text: str) -> int:
    """Rough token count estimate (words × 1.3).

    Good enough for budget tracking; not a substitute for
    a real tokenizer.
    """
    words = len(text.split())
    return int(words * 1.3)
