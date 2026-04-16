"""
Centralized configuration for the Tree-of-Thought reasoning engine.

All search, scoring, and model parameters are managed here via
a single `ToTConfig` dataclass for clean experiment management.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ToTConfig:
    """Configuration for the Tree-of-Thought reasoning engine.

    Attributes are grouped into four categories:
    - Search parameters control beam search behavior
    - Scoring weights control multi-factor evaluation
    - Model parameters control LLM inference
    - Runtime parameters control logging and reproducibility
    """

    # ── Search Parameters ──────────────────────────────────────────────
    beam_width: int = 3
    """Number of reasoning paths retained at each depth level."""

    max_depth: int = 4
    """Maximum number of reasoning steps (tree depth)."""

    n_candidates: int = 3
    """Number of candidate hypotheses generated per node expansion."""

    early_stop_threshold: float = 0.95
    """Score threshold for early termination of search."""

    # ── Scoring Weights ────────────────────────────────────────────────
    validity_weight: float = 0.4
    """Weight for logical validity factor in composite score."""

    confidence_weight: float = 0.3
    """Weight for confidence factor in composite score."""

    consistency_weight: float = 0.3
    """Weight for consistency factor in composite score."""

    # ── Model Parameters ───────────────────────────────────────────────
    model_name: str = "nvidia/nemotron-3-nano-30b"
    """Model identifier for the LLM backend."""

    temperature: float = 0.7
    """Sampling temperature for thought generation."""

    scoring_temperature: float = 0.2
    """Lower temperature for more deterministic scoring."""

    max_tokens: int = 512
    """Maximum tokens per LLM generation call."""

    top_p: float = 0.9
    """Nucleus sampling parameter."""

    # ── Scoring Mode ───────────────────────────────────────────────────
    use_llm_scoring: bool = True
    """If True, use LLM-as-judge scoring. If False, use rule-based fallback."""

    # ── Runtime ────────────────────────────────────────────────────────
    verbose: bool = True
    """Enable detailed logging output."""

    seed: int = 42
    """Random seed for reproducibility."""

    log_file: Optional[str] = None
    """Optional path to write structured logs."""

    # ── Synthesis ──────────────────────────────────────────────────────
    top_k_synthesis: int = 3
    """Number of top reasoning paths to consider during answer synthesis."""

    def __post_init__(self) -> None:
        """Validate configuration values."""
        assert self.beam_width >= 1, "beam_width must be >= 1"
        assert self.max_depth >= 1, "max_depth must be >= 1"
        assert self.n_candidates >= 1, "n_candidates must be >= 1"
        assert 0.0 < self.early_stop_threshold <= 1.0, (
            "early_stop_threshold must be in (0, 1]"
        )

        weights = [self.validity_weight, self.confidence_weight, self.consistency_weight]
        assert all(w >= 0 for w in weights), "All scoring weights must be non-negative"
        weight_sum = sum(weights)
        assert abs(weight_sum - 1.0) < 1e-6, (
            f"Scoring weights must sum to 1.0, got {weight_sum:.4f}"
        )

    def get_scoring_weights(self) -> dict[str, float]:
        """Return scoring weights as a dictionary."""
        return {
            "validity": self.validity_weight,
            "confidence": self.confidence_weight,
            "consistency": self.consistency_weight,
        }

    def summary(self) -> str:
        """Return a human-readable summary of the configuration."""
        lines = [
            "╔══════════════════════════════════════════╗",
            "║     Tree-of-Thought Configuration        ║",
            "╠══════════════════════════════════════════╣",
            f"║  Beam Width     : {self.beam_width:<22} ║",
            f"║  Max Depth      : {self.max_depth:<22} ║",
            f"║  Candidates/Node: {self.n_candidates:<22} ║",
            f"║  Early Stop     : {self.early_stop_threshold:<22} ║",
            "╠══════════════════════════════════════════╣",
            f"║  Validity Wt    : {self.validity_weight:<22} ║",
            f"║  Confidence Wt  : {self.confidence_weight:<22} ║",
            f"║  Consistency Wt : {self.consistency_weight:<22} ║",
            "╠══════════════════════════════════════════╣",
            f"║  Model          : {self.model_name[:22]:<22} ║",
            f"║  Temperature    : {self.temperature:<22} ║",
            f"║  LLM Scoring    : {str(self.use_llm_scoring):<22} ║",
            "╚══════════════════════════════════════════╝",
        ]
        return "\n".join(lines)
