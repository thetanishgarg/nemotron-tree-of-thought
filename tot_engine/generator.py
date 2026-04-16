"""
ThoughtGenerator — Produces candidate next-step reasoning hypotheses.

Uses an LLM to generate diverse continuation thoughts from a given
tree node, controlled by temperature and structured prompting.
Supports a mock mode for testing without API calls.
"""

from __future__ import annotations

import json
import logging
import random
from typing import Callable, Optional, Protocol

from tot_engine.tree_node import TreeNode

logger = logging.getLogger("tot_engine")


# ── LLM Callable Protocol ─────────────────────────────────────────────

class LLMCallable(Protocol):
    """Protocol for the LLM function expected by the generator.

    The callable should accept a prompt string and keyword arguments
    (temperature, max_tokens, etc.) and return the generated text.
    """

    def __call__(self, prompt: str, **kwargs) -> str: ...


# ── Mock LLM for Testing ──────────────────────────────────────────────

class MockLLM:
    """Deterministic mock LLM for unit testing and dry runs.

    Produces numbered placeholder thoughts so that tree construction,
    beam pruning, and path reconstruction can be validated without
    any real model calls.
    """

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._call_count = 0

    def __call__(self, prompt: str, **kwargs) -> str:
        self._call_count += 1

        # Detect if this is a scoring prompt
        if "logical_validity" in prompt and "confidence" in prompt:
            v = self._rng.randint(5, 10)
            c = self._rng.randint(5, 10)
            s = self._rng.randint(5, 10)
            return json.dumps({
                "logical_validity": v,
                "confidence": c,
                "consistency": s,
            })

        # Detect if this is a terminal/synthesis prompt
        if "final answer" in prompt.lower() or "\\boxed{}" in prompt.lower():
            return f"After careful analysis, the answer is \\boxed{{42}}"

        # Default: generate a reasoning step
        return (
            f"Reasoning step (call #{self._call_count}): "
            f"Analyzing the pattern, we observe that "
            f"element {self._rng.randint(1, 100)} maps to "
            f"value {self._rng.randint(1, 100)} via the transformation rule."
        )

    @property
    def call_count(self) -> int:
        return self._call_count


# ── Thought Generator ─────────────────────────────────────────────────

class ThoughtGenerator:
    """Generates candidate next-step reasoning hypotheses via LLM.

    For each node in the reasoning tree, this class produces
    `n_candidates` diverse continuation thoughts by calling the LLM
    with structured prompts that request exactly ONE reasoning step.

    Args:
        llm_fn:      Callable that takes (prompt, **kwargs) → str.
        temperature: Sampling temperature for diversity.
        max_tokens:  Maximum tokens per generation call.
        top_p:       Nucleus sampling parameter.
    """

    def __init__(
        self,
        llm_fn: LLMCallable,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 0.9,
    ):
        self._llm_fn = llm_fn
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p

    def generate(
        self,
        node: TreeNode,
        problem: str,
        n_candidates: int = 3,
        max_depth: int = 4,
    ) -> list[str]:
        """Generate multiple next-step reasoning hypotheses.

        Args:
            node:         Current tree node to expand from.
            problem:      Original problem statement.
            n_candidates: Number of diverse hypotheses to generate.
            max_depth:    Maximum tree depth (to determine if terminal).

        Returns:
            List of candidate reasoning step strings.
        """
        reasoning_so_far = node.get_full_context()
        next_depth = node.depth + 1
        is_terminal = next_depth >= max_depth

        prompt = self._build_prompt(
            problem=problem,
            reasoning_so_far=reasoning_so_far,
            depth=next_depth,
            is_terminal=is_terminal,
        )

        candidates: list[str] = []
        seen: set[str] = set()

        for i in range(n_candidates):
            # Vary temperature slightly for diversity across candidates
            temp = self.temperature + (i * 0.05)
            temp = min(temp, 1.0)

            try:
                response = self._llm_fn(
                    prompt,
                    temperature=temp,
                    max_tokens=self.max_tokens,
                    top_p=self.top_p,
                )
                response = response.strip()

                # Deduplicate exact matches
                if response and response not in seen:
                    candidates.append(response)
                    seen.add(response)
                    logger.debug(
                        f"  Generated candidate {len(candidates)}/{n_candidates} "
                        f"for node {node.node_id} (depth {next_depth})"
                    )
            except Exception as e:
                logger.warning(
                    f"  Generation failed for node {node.node_id}, "
                    f"candidate {i + 1}: {e}"
                )

        if not candidates:
            logger.warning(
                f"  No candidates generated for node {node.node_id}; "
                f"falling back to a generic step."
            )
            candidates.append(
                "Let me reconsider the problem from a different angle."
            )

        logger.debug(
            f"  Generated {len(candidates)} unique candidates "
            f"for node {node.node_id}"
        )
        return candidates

    def _build_prompt(
        self,
        problem: str,
        reasoning_so_far: str,
        depth: int,
        is_terminal: bool,
    ) -> str:
        """Build the structured prompt for thought generation."""
        if is_terminal:
            instruction = (
                "Based on your reasoning so far, provide your FINAL answer. "
                "Wrap your answer inside \\boxed{}. "
                "Make sure to clearly state the final answer."
            )
        else:
            instruction = (
                "Provide the NEXT single reasoning step. "
                "Do NOT jump to the final answer yet. "
                "Focus on exactly one logical deduction, computation, "
                "or observation. Be specific and precise."
            )

        parts = [
            (
                "You are a world-class reasoning expert solving a problem "
                "step by step. Each step should make clear, verifiable progress "
                "toward the solution.\n"
            ),
            f"**Problem:**\n{problem}\n",
        ]

        if reasoning_so_far.strip():
            parts.append(f"**Reasoning so far:**\n{reasoning_so_far}\n")

        parts.append(f"**Instruction:** {instruction}")

        return "\n".join(parts)
