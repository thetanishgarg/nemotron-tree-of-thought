"""
AnswerSynthesizer — Final answer assembly from top reasoning paths.

Takes the top-k completed reasoning paths from beam search and
produces a single final answer. Handles consensus detection and
disagreement resolution via a synthesis prompt.
"""

from __future__ import annotations

import logging
from typing import Callable

from tot_engine.beam_search import SearchResult, BeamSearchEngine
from utils import extract_boxed_answer

logger = logging.getLogger("tot_engine")


class AnswerSynthesizer:
    """Synthesizes a final answer from multiple reasoning paths.

    Strategy:
    1. Collect the top-k terminal reasoning paths.
    2. Extract candidate answers from each path.
    3. If all paths agree → return the consensus answer.
    4. If paths disagree → use a synthesis prompt to adjudicate.

    Args:
        llm_fn:      LLM callable for synthesis prompts.
        engine:      BeamSearchEngine instance (for path extraction).
        top_k:       Number of top paths to consider.
        temperature: Temperature for synthesis LLM call.
    """

    def __init__(
        self,
        llm_fn: Callable,
        engine: BeamSearchEngine,
        top_k: int = 3,
        temperature: float = 0.3,
    ):
        self._llm_fn = llm_fn
        self._engine = engine
        self.top_k = top_k
        self.temperature = temperature

    def synthesize(self, result: SearchResult, problem: str) -> str:
        """Produce the final answer from beam search results.

        Args:
            result:  SearchResult from BeamSearchEngine.search().
            problem: Original problem statement.

        Returns:
            Final answer string (contents of \\boxed{}).
        """
        # Get top-k reasoning paths
        top_paths = self._engine.get_top_k_paths(result, k=self.top_k)

        if not top_paths:
            logger.warning("No reasoning paths available for synthesis")
            return result.best_answer

        # Extract candidate answers from each path
        candidate_answers = self._extract_candidates(top_paths)

        logger.info(
            f"Synthesis: {len(top_paths)} paths, "
            f"{len(candidate_answers)} candidate answers"
        )

        # Check for consensus
        if candidate_answers and self._has_consensus(candidate_answers):
            consensus = candidate_answers[0]
            logger.info(f"  ✓ Consensus reached: {consensus}")
            return consensus

        # No consensus → use LLM synthesis
        logger.info("  ✗ No consensus — running synthesis prompt")
        return self._llm_synthesize(problem, top_paths)

    def _extract_candidates(self, paths: list[list[str]]) -> list[str]:
        """Extract boxed answers from each reasoning path's final step."""
        candidates: list[str] = []
        for path in paths:
            if path:
                # Check the last step for a boxed answer
                last_step = path[-1]
                answer = extract_boxed_answer(last_step)
                if answer:
                    candidates.append(answer)
        return candidates

    def _has_consensus(self, candidates: list[str]) -> bool:
        """Check if all candidate answers agree.

        Normalizes answers by stripping whitespace and lowercasing
        before comparison.
        """
        if not candidates:
            return False
        normalized = [c.strip().lower() for c in candidates]
        return len(set(normalized)) == 1

    def _llm_synthesize(
        self, problem: str, paths: list[list[str]]
    ) -> str:
        """Use an LLM synthesis prompt to resolve disagreement.

        Presents all candidate reasoning paths and asks the model
        to select the most sound reasoning and produce a final answer.
        """
        # Format each path as numbered steps
        path_sections: list[str] = []
        for i, path in enumerate(paths, 1):
            steps = path[1:]  # Skip root (problem statement)
            numbered = [f"  Step {j}: {s}" for j, s in enumerate(steps, 1)]
            section = f"--- Reasoning Path {i} ---\n" + "\n".join(numbered)
            path_sections.append(section)

        paths_text = "\n\n".join(path_sections)

        prompt = (
            "You are a world-class reasoning expert. "
            "Multiple reasoning paths have been explored for the problem below. "
            "Carefully analyze each path, identify which reasoning chain is most "
            "logically sound, and provide the correct final answer.\n\n"
            f"**Problem:**\n{problem}\n\n"
            f"**Candidate Reasoning Paths:**\n{paths_text}\n\n"
            "After your analysis, state the final answer inside \\boxed{}."
        )

        try:
            response = self._llm_fn(
                prompt,
                temperature=self.temperature,
                max_tokens=512,
            )
            answer = extract_boxed_answer(response)
            if answer:
                logger.info(f"  Synthesized answer: {answer}")
                return answer
            else:
                logger.warning(
                    "  Synthesis response missing \\boxed{}; "
                    "returning raw response."
                )
                return response.strip()
        except Exception as e:
            logger.error(f"  Synthesis failed: {e}")
            # Fallback to best single-path answer
            return self._extract_candidates(paths)[0] if paths else ""

    def synthesize_full(self, result: SearchResult, problem: str) -> dict:
        """Extended synthesis returning full diagnostics.

        Returns:
            Dict with keys: answer, method, candidate_answers,
            n_paths, best_score.
        """
        top_paths = self._engine.get_top_k_paths(result, k=self.top_k)
        candidates = self._extract_candidates(top_paths)
        has_cons = self._has_consensus(candidates)

        if has_cons:
            answer = candidates[0]
            method = "consensus"
        elif candidates:
            answer = self._llm_synthesize(problem, top_paths)
            method = "llm_synthesis"
        else:
            answer = result.best_answer
            method = "fallback"

        return {
            "answer": answer,
            "method": method,
            "candidate_answers": candidates,
            "n_paths": len(top_paths),
            "best_score": result.best_node.score if result.best_node else 0.0,
        }
