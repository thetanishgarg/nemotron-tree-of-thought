"""
ThoughtScorer — Multi-factor evaluation of reasoning steps.

Supports two modes:
1. LLM-as-judge: Prompts the model to rate logical validity,
   confidence, and consistency in a single structured call.
2. Rule-based fallback: Heuristic scoring using pattern matching
   and text analysis (cheaper, useful for ablations).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Callable

from tot_engine.tree_node import TreeNode

logger = logging.getLogger("tot_engine")


class ThoughtScorer:
    """Multi-factor scoring of reasoning tree nodes.

    Each node is evaluated on three dimensions, each scored 1-10:
    - **Logical validity**: Does this step follow from prior steps?
    - **Confidence**: How likely correct is this step?
    - **Consistency**: Is this step consistent with all prior reasoning?

    The composite score is a weighted average normalized to [0, 1].

    Args:
        llm_fn:          Callable for LLM-based scoring (prompt → str).
        weights:         Dict mapping factor names to their weights.
        use_llm_scoring: If False, skip LLM calls and use rule-based heuristics.
        temperature:     Temperature for scoring LLM calls (low = deterministic).
    """

    # Factor names must match these keys
    FACTORS = ("validity", "confidence", "consistency")

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        weights: dict[str, float] | None = None,
        use_llm_scoring: bool = True,
        temperature: float = 0.2,
    ):
        self._llm_fn = llm_fn
        self._weights = weights or {
            "validity": 0.4,
            "confidence": 0.3,
            "consistency": 0.3,
        }
        self.use_llm_scoring = use_llm_scoring
        self.temperature = temperature

        # Validate weights
        assert set(self._weights.keys()) == set(self.FACTORS), (
            f"Weights must have keys {self.FACTORS}, got {set(self._weights.keys())}"
        )

    def score(self, node: TreeNode, problem: str) -> float:
        """Score a reasoning node and update its score fields.

        Args:
            node:    The TreeNode to evaluate.
            problem: The original problem statement.

        Returns:
            Composite score in [0, 1].
        """
        if self.use_llm_scoring:
            breakdown = self._llm_score(node, problem)
        else:
            breakdown = self._rule_based_score(node, problem)

        # Store per-factor breakdown on the node
        node.score_breakdown = breakdown

        # Compute weighted composite (factors are 1-10, normalize to 0-1)
        composite = sum(
            self._weights[factor] * (breakdown[factor] / 10.0)
            for factor in self.FACTORS
        )

        # Clamp to [0, 1] for safety
        composite = max(0.0, min(1.0, composite))
        node.score = composite

        logger.debug(
            f"  Scored node {node.node_id}: {composite:.3f} "
            f"(v={breakdown['validity']}, c={breakdown['confidence']}, "
            f"s={breakdown['consistency']})"
        )

        return composite

    # ── LLM-Based Scoring ──────────────────────────────────────────────

    def _llm_score(self, node: TreeNode, problem: str) -> dict[str, float]:
        """Use LLM-as-judge to evaluate a reasoning step.

        Makes a single LLM call that returns structured JSON with
        all three factor scores, minimizing API overhead.
        """
        reasoning_path = node.get_full_context()
        current_step = node.thought

        prompt = self._build_scoring_prompt(problem, reasoning_path, current_step)

        try:
            response = self._llm_fn(
                prompt,
                temperature=self.temperature,
                max_tokens=100,
            )
            return self._parse_scoring_response(response)
        except Exception as e:
            logger.warning(
                f"  LLM scoring failed for node {node.node_id}: {e}. "
                f"Falling back to rule-based scoring."
            )
            return self._rule_based_score(node, problem)

    def _build_scoring_prompt(
        self,
        problem: str,
        reasoning_path: str,
        current_step: str,
    ) -> str:
        """Build the structured scoring prompt."""
        return (
            "You are a critical reasoning evaluator. Evaluate the following "
            "reasoning step in the context of the problem and prior reasoning.\n\n"
            f"**Problem:**\n{problem}\n\n"
            f"**Prior reasoning:**\n{reasoning_path}\n\n"
            f"**Current step to evaluate:**\n{current_step}\n\n"
            "Rate the current step on three factors (each 1-10):\n"
            "1. **logical_validity**: Does this step follow logically?\n"
            "2. **confidence**: How confident are you in its correctness?\n"
            "3. **consistency**: Is it consistent with all prior reasoning?\n\n"
            "Respond ONLY with a JSON object:\n"
            '{"logical_validity": <int>, "confidence": <int>, "consistency": <int>}'
        )

    def _parse_scoring_response(self, response: str) -> dict[str, float]:
        """Parse the LLM's JSON scoring response.

        Handles common edge cases: markdown code fences, extra text, etc.
        Falls back to moderate defaults if parsing fails entirely.
        """
        # Strip markdown code fences if present
        cleaned = response.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        # Try to extract JSON object
        json_match = re.search(r"\{[^{}]*\}", cleaned)
        if json_match:
            cleaned = json_match.group(0)

        try:
            data = json.loads(cleaned)
            return {
                "validity": self._clamp_score(data.get("logical_validity", 5)),
                "confidence": self._clamp_score(data.get("confidence", 5)),
                "consistency": self._clamp_score(data.get("consistency", 5)),
            }
        except (json.JSONDecodeError, TypeError, KeyError) as e:
            logger.warning(f"  Failed to parse scoring response: {e}")
            return {"validity": 5.0, "confidence": 5.0, "consistency": 5.0}

    @staticmethod
    def _clamp_score(value: float | int) -> float:
        """Clamp a score to the valid [1, 10] range."""
        try:
            return float(max(1, min(10, int(value))))
        except (ValueError, TypeError):
            return 5.0

    # ── Rule-Based Fallback Scoring ────────────────────────────────────

    def _rule_based_score(
        self, node: TreeNode, problem: str
    ) -> dict[str, float]:
        """Heuristic scoring without LLM calls.

        Evaluates quality through textual signal analysis:
        - Validity: Checks for logical connectors and structure
        - Confidence: Checks for hedging language vs. assertive language
        - Consistency: Checks for contradictions and repetition
        """
        text = node.thought.lower()
        prior_context = node.get_full_context().lower()

        # ── Logical validity heuristics ──
        validity = 5.0
        logic_markers = [
            "therefore", "thus", "because", "since", "given that",
            "it follows", "we can see", "this means", "implies",
            "from this", "applying", "substituting", "computing",
        ]
        validity += sum(1.0 for m in logic_markers if m in text)
        validity = min(validity, 9.0)

        # Penalize very short or empty reasoning
        if len(text.split()) < 5:
            validity -= 2.0

        # ── Confidence heuristics ──
        confidence = 6.0
        hedging = ["maybe", "perhaps", "might", "unclear", "not sure", "possibly"]
        assertive = ["clearly", "obviously", "definitely", "must be", "exactly"]

        confidence -= sum(1.0 for h in hedging if h in text)
        confidence += sum(0.5 for a in assertive if a in text)

        # Bonus for mathematical expressions
        if re.search(r"\d+\s*[+\-*/=]\s*\d+", text):
            confidence += 1.0

        # ── Consistency heuristics ──
        consistency = 7.0
        contradiction_pairs = [
            ("increase", "decrease"),
            ("positive", "negative"),
            ("true", "false"),
            ("greater", "less"),
            ("add", "subtract"),
        ]
        for pos, neg in contradiction_pairs:
            if pos in text and neg in prior_context:
                # Check if it's actually contradicting or just discussing
                consistency -= 0.5

        # Penalize exact repetition of prior steps
        prior_steps = prior_context.split("\n")
        for step in prior_steps:
            step = step.strip()
            if step and text.strip() == step:
                consistency -= 3.0
                break

        # Reward answer at terminal depth
        if node.is_terminal and "\\boxed{" in node.thought:
            confidence += 1.0
            validity += 1.0

        return {
            "validity": max(1.0, min(10.0, validity)),
            "confidence": max(1.0, min(10.0, confidence)),
            "consistency": max(1.0, min(10.0, consistency)),
        }
