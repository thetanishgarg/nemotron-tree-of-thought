"""
BeamSearchEngine — Core search orchestrator for Tree-of-Thought.

Maintains a beam of the top-k most promising reasoning paths,
expanding each by generating candidate next steps, scoring them,
and pruning to retain only the best branches.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

from config import ToTConfig
from tot_engine.tree_node import TreeNode
from tot_engine.generator import ThoughtGenerator
from tot_engine.scorer import ThoughtScorer

logger = logging.getLogger("tot_engine")


# ── Search Result Container ───────────────────────────────────────────

@dataclass
class SearchResult:
    """Container for beam search results.

    Attributes:
        best_node:       The highest-scoring terminal node found.
        best_path:       Ordered reasoning steps from root to best node.
        best_answer:     Extracted answer text (if any).
        root:            Root node of the full search tree.
        all_terminal:    All terminal nodes found during search.
        stats:           Dictionary of search statistics.
    """

    best_node: TreeNode | None = None
    best_path: list[str] = field(default_factory=list)
    best_answer: str = ""
    root: TreeNode | None = None
    all_terminal: list[TreeNode] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def summary(self) -> str:
        """Return a human-readable summary of the search result."""
        lines = [
            "╔══════════════════════════════════════════╗",
            "║         Beam Search Results              ║",
            "╠══════════════════════════════════════════╣",
        ]
        if self.best_node:
            lines.append(
                f"║  Best Score     : {self.best_node.score:.4f}            ║"
            )
        lines.extend([
            f"║  Best Answer    : {self.best_answer[:22]:<22} ║",
            f"║  Path Length    : {len(self.best_path):<22} ║",
            f"║  Terminal Nodes : {len(self.all_terminal):<22} ║",
            f"║  Total LLM Calls: {self.stats.get('total_llm_calls', '?')!s:<21} ║",
            f"║  Search Time    : {self.stats.get('elapsed_time', '?')!s:<21} ║",
            "╚══════════════════════════════════════════╝",
        ])
        return "\n".join(lines)


# ── Beam Search Engine ─────────────────────────────────────────────────

class BeamSearchEngine:
    """Beam search over the Tree-of-Thought reasoning space.

    Algorithm:
        1. Initialize beam with a root node containing the problem.
        2. At each depth level:
           a. For each node in the beam, generate n_candidates children.
           b. Score every child node.
           c. Select the top beam_width children → new beam.
           d. If any child exceeds early_stop_threshold → exit early.
        3. Return the best terminal node and its full reasoning path.

    Args:
        config:    ToTConfig instance with search parameters.
        llm_fn:    LLM callable (prompt, **kwargs) → str.
        generator: Optional pre-configured ThoughtGenerator.
        scorer:    Optional pre-configured ThoughtScorer.
    """

    def __init__(
        self,
        config: ToTConfig,
        llm_fn: Callable,
        generator: ThoughtGenerator | None = None,
        scorer: ThoughtScorer | None = None,
    ):
        self.config = config

        self.generator = generator or ThoughtGenerator(
            llm_fn=llm_fn,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            top_p=config.top_p,
        )

        self.scorer = scorer or ThoughtScorer(
            llm_fn=llm_fn,
            weights=config.get_scoring_weights(),
            use_llm_scoring=config.use_llm_scoring,
            temperature=config.scoring_temperature,
        )

        self._llm_call_count = 0

    def search(self, problem: str) -> SearchResult:
        """Execute beam search for the given problem.

        Args:
            problem: The problem statement to reason about.

        Returns:
            SearchResult with the best reasoning path and answer.
        """
        start_time = time.perf_counter()
        self._llm_call_count = 0

        # ── Initialize ─────────────────────────────────────────────────
        root = TreeNode(thought=problem, depth=0, score=1.0)
        beam: list[TreeNode] = [root]
        all_terminal: list[TreeNode] = []

        logger.info(
            f"Starting beam search: width={self.config.beam_width}, "
            f"depth={self.config.max_depth}, "
            f"candidates={self.config.n_candidates}"
        )

        # ── Search Loop ────────────────────────────────────────────────
        for depth in range(1, self.config.max_depth + 1):
            is_terminal_depth = depth >= self.config.max_depth
            all_children: list[TreeNode] = []

            logger.info(
                f"── Depth {depth}/{self.config.max_depth} "
                f"(beam size: {len(beam)}) ──"
            )

            for beam_node in beam:
                # Generate candidate thoughts
                candidates = self.generator.generate(
                    node=beam_node,
                    problem=problem,
                    n_candidates=self.config.n_candidates,
                    max_depth=self.config.max_depth,
                )
                self._llm_call_count += len(candidates)

                # Create child nodes and score them
                for thought_text in candidates:
                    child = beam_node.add_child(
                        thought=thought_text,
                        is_terminal=is_terminal_depth,
                    )

                    self.scorer.score(child, problem)
                    self._llm_call_count += 1  # scoring call

                    all_children.append(child)

                    if is_terminal_depth:
                        all_terminal.append(child)

            # ── Beam Selection ─────────────────────────────────────────
            all_children.sort(key=lambda n: n.score, reverse=True)
            beam = all_children[: self.config.beam_width]

            # Log beam state
            for i, node in enumerate(beam):
                thought_preview = (
                    node.thought[:80] + "…"
                    if len(node.thought) > 80
                    else node.thought
                )
                logger.info(
                    f"  Beam[{i}] score={node.score:.3f}: {thought_preview}"
                )

            # ── Early Stopping ─────────────────────────────────────────
            if self._check_early_stop(beam):
                logger.info(
                    f"  ⚡ Early stop triggered at depth {depth} "
                    f"(threshold={self.config.early_stop_threshold})"
                )
                # Mark surviving beam nodes as terminal if not already
                for node in beam:
                    if not node.is_terminal:
                        node.is_terminal = True
                        all_terminal.append(node)
                break

        # ── Collect Results ────────────────────────────────────────────
        elapsed = time.perf_counter() - start_time
        result = self._build_result(root, all_terminal, elapsed)

        logger.info(f"\n{result.summary()}")
        return result

    def _check_early_stop(self, beam: list[TreeNode]) -> bool:
        """Check if any beam node exceeds the early stop threshold."""
        for node in beam:
            if node.score >= self.config.early_stop_threshold:
                return True
        return False

    def _build_result(
        self,
        root: TreeNode,
        all_terminal: list[TreeNode],
        elapsed: float,
    ) -> SearchResult:
        """Construct the SearchResult from search state."""
        from utils import extract_boxed_answer

        result = SearchResult(
            root=root,
            all_terminal=all_terminal,
            stats={
                "total_llm_calls": self._llm_call_count,
                "elapsed_time": f"{elapsed:.2f}s",
                "tree_size": root.get_subtree_size(),
                "terminal_count": len(all_terminal),
                "beam_width": self.config.beam_width,
                "max_depth": self.config.max_depth,
            },
        )

        if all_terminal:
            best = max(all_terminal, key=lambda n: n.score)
            result.best_node = best
            result.best_path = best.get_reasoning_path()
            result.best_answer = extract_boxed_answer(best.thought) or best.thought
        else:
            # Fallback: use the highest-scoring leaf if no terminal nodes
            leaves = root.get_leaf_nodes()
            if leaves:
                best = max(leaves, key=lambda n: n.score)
                result.best_node = best
                result.best_path = best.get_reasoning_path()
                result.best_answer = (
                    extract_boxed_answer(best.thought) or best.thought
                )

        return result

    def get_top_k_paths(
        self, result: SearchResult, k: int = 3
    ) -> list[list[str]]:
        """Extract the top-k reasoning paths from search results.

        Args:
            result: SearchResult from a completed search.
            k:      Number of top paths to return.

        Returns:
            List of reasoning paths, each a list of step strings.
        """
        if not result.all_terminal:
            return [result.best_path] if result.best_path else []

        sorted_terminal = sorted(
            result.all_terminal, key=lambda n: n.score, reverse=True
        )
        paths = []
        for node in sorted_terminal[:k]:
            paths.append(node.get_reasoning_path())
        return paths
