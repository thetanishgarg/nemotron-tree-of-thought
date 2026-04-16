#!/usr/bin/env python3
"""
run_tot.py — CLI entry point for the Tree-of-Thought reasoning engine.

Runs the full ToT pipeline on a single problem or a JSON file of problems.
Supports --mock mode for testing without any LLM API calls.

Usage:
    python run_tot.py --problem "What is 2 + 2?"
    python run_tot.py --file problems.json
    python run_tot.py --mock --problem "Test problem"
    python run_tot.py --mock --beam-width 5 --max-depth 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import ToTConfig
from tot_engine.generator import MockLLM
from tot_engine.beam_search import BeamSearchEngine
from tot_engine.synthesizer import AnswerSynthesizer
from utils import setup_logging, set_seed, Timer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Tree-of-Thought Reasoning Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Mock mode (no API needed)
  python run_tot.py --mock --problem "What is 15 * 23?"

  # Custom beam parameters
  python run_tot.py --mock --beam-width 5 --max-depth 3 --n-candidates 4

  # Process a JSON file
  python run_tot.py --mock --file problems.json

  # Verbose debug output
  python run_tot.py --mock --verbose --problem "Solve x^2 = 16"
        """,
    )

    # Input source
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--problem", type=str, help="Single problem statement to solve"
    )
    input_group.add_argument(
        "--file", type=str, help="Path to JSON file with problems"
    )

    # Engine mode
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM (deterministic, no API calls)",
    )

    # Search parameters
    parser.add_argument("--beam-width", type=int, default=3, help="Beam width (default: 3)")
    parser.add_argument("--max-depth", type=int, default=4, help="Max search depth (default: 4)")
    parser.add_argument("--n-candidates", type=int, default=3, help="Candidates per node (default: 3)")
    parser.add_argument("--early-stop", type=float, default=0.95, help="Early stop threshold (default: 0.95)")

    # Scoring
    parser.add_argument(
        "--rule-scoring",
        action="store_true",
        help="Use rule-based scoring instead of LLM scoring",
    )

    # Runtime
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--show-tree", action="store_true", help="Display the full reasoning tree")

    return parser.parse_args()


def run_single_problem(
    problem: str,
    config: ToTConfig,
    llm_fn,
    show_tree: bool = False,
) -> dict:
    """Run the full ToT pipeline on a single problem.

    Returns:
        Dict with keys: problem, answer, method, score, stats.
    """
    logger = setup_logging(verbose=config.verbose)
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Problem: {problem[:100]}...")
    logger.info(f"{'=' * 60}\n")

    # Print config
    if config.verbose:
        print(config.summary())
        print()

    # ── Beam Search ────────────────────────────────────────────────────
    engine = BeamSearchEngine(config=config, llm_fn=llm_fn)

    with Timer("Beam Search") as t:
        result = engine.search(problem)

    # ── Synthesis ──────────────────────────────────────────────────────
    synthesizer = AnswerSynthesizer(
        llm_fn=llm_fn,
        engine=engine,
        top_k=config.top_k_synthesis,
    )

    synthesis = synthesizer.synthesize_full(result, problem)

    # ── Display Results ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    print(f"\n📋 Problem:  {problem}")
    print(f"✅ Answer:   {synthesis['answer']}")
    print(f"🔍 Method:   {synthesis['method']}")
    print(f"📊 Score:    {synthesis['best_score']:.4f}")
    print(f"🌳 Paths:    {synthesis['n_paths']}")
    print(f"⏱  Time:     {t.elapsed:.2f}s")
    print(f"📞 LLM Calls: {result.stats.get('total_llm_calls', '?')}")

    if synthesis["candidate_answers"]:
        print(f"\n📝 Candidate answers from top paths:")
        for i, ans in enumerate(synthesis["candidate_answers"], 1):
            print(f"   Path {i}: {ans}")

    # ── Reasoning Path ─────────────────────────────────────────────────
    if result.best_path:
        print(f"\n🧠 Best Reasoning Path:")
        for i, step in enumerate(result.best_path):
            if i == 0:
                print(f"   [Root] {step[:100]}...")
            else:
                step_preview = step[:120] + "…" if len(step) > 120 else step
                print(f"   [Step {i}] {step_preview}")

    # ── Full Tree ──────────────────────────────────────────────────────
    if show_tree and result.root:
        print(f"\n🌲 Full Reasoning Tree:")
        print(result.root.display_tree())

    print("\n" + "=" * 60)

    return {
        "problem": problem,
        "answer": synthesis["answer"],
        "method": synthesis["method"],
        "score": synthesis["best_score"],
        "stats": result.stats,
        "candidate_answers": synthesis["candidate_answers"],
    }


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # ── Build Config ───────────────────────────────────────────────────
    config = ToTConfig(
        beam_width=args.beam_width,
        max_depth=args.max_depth,
        n_candidates=args.n_candidates,
        early_stop_threshold=args.early_stop,
        use_llm_scoring=not args.rule_scoring,
        verbose=args.verbose,
        seed=args.seed,
    )

    set_seed(config.seed)

    # ── Select LLM ─────────────────────────────────────────────────────
    if args.mock:
        print("🤖 Using Mock LLM (no API calls)\n")
        llm_fn = MockLLM(seed=config.seed)
    else:
        # TODO: Replace with your actual LLM callable
        # Examples:
        #   - Kaggle: kagglehub model inference
        #   - NVIDIA NIM: requests to NIM endpoint
        #   - Local: vLLM / transformers pipeline
        print(
            "⚠️  No real LLM configured. Use --mock for testing, "
            "or implement your LLM callable in run_tot.py"
        )
        sys.exit(1)

    # ── Load Problems ──────────────────────────────────────────────────
    if args.problem:
        problems = [args.problem]
    else:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"❌ File not found: {file_path}")
            sys.exit(1)
        with open(file_path) as f:
            data = json.load(f)
        # Support both list of strings and list of dicts with "problem" key
        if isinstance(data, list):
            problems = [
                d["problem"] if isinstance(d, dict) else d for d in data
            ]
        else:
            print(f"❌ Expected a JSON array, got {type(data).__name__}")
            sys.exit(1)

    # ── Run Pipeline ───────────────────────────────────────────────────
    results = []
    for i, problem in enumerate(problems, 1):
        if len(problems) > 1:
            print(f"\n{'#' * 60}")
            print(f"# Problem {i}/{len(problems)}")
            print(f"{'#' * 60}")

        result = run_single_problem(
            problem=problem,
            config=config,
            llm_fn=llm_fn,
            show_tree=args.show_tree,
        )
        results.append(result)

    # ── Summary for multi-problem runs ─────────────────────────────────
    if len(results) > 1:
        print(f"\n{'=' * 60}")
        print(f"BATCH SUMMARY ({len(results)} problems)")
        print(f"{'=' * 60}")
        for i, r in enumerate(results, 1):
            print(
                f"  [{i}] Score={r['score']:.3f} | "
                f"Method={r['method']} | "
                f"Answer={r['answer'][:40]}"
            )


if __name__ == "__main__":
    main()
