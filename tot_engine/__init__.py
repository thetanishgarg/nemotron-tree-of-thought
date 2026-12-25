"""
Tree-of-Thought (ToT) Reasoning Engine
=======================================

A modular beam-search-based reasoning framework for the
NVIDIA Nemotron Kaggle Challenge.

Core components:
- TreeNode: Data structure for reasoning branches
- ThoughtGenerator: LLM-based hypothesis generation
- ThoughtScorer: Multi-factor reasoning evaluation
- BeamSearchEngine: Core search orchestrator
- AnswerSynthesizer: Final answer assembly from top paths

Usage:
    from tot_engine import BeamSearchEngine, ToTConfig

    config = ToTConfig(beam_width=3, max_depth=4)
    engine = BeamSearchEngine(config=config, llm_fn=your_llm_callable)
    result = engine.search("Your problem statement here")
    print(result.best_answer)
"""

from tot_engine.tree_node import TreeNode
from tot_engine.generator import ThoughtGenerator
from tot_engine.scorer import ThoughtScorer
from tot_engine.beam_search import BeamSearchEngine, SearchResult
from tot_engine.synthesizer import AnswerSynthesizer
from tot_engine.gguf_llm import GGUFLLM
from tot_engine.hybrid_solver import HybridSolver, SolverResult

__all__ = [
    "TreeNode",
    "ThoughtGenerator",
    "ThoughtScorer",
    "BeamSearchEngine",
    "SearchResult",
    "AnswerSynthesizer",
    "GGUFLLM",
    "HybridSolver",
    "SolverResult",
]

__version__ = "0.1.0"
