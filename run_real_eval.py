#!/usr/bin/env python3
"""Local real-backend evaluation and smoke runner."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from submission import DEFAULT_MODEL_FILE, DEFAULT_MODEL_REPO, LazyRealModel, run_audit
from tot_engine.hybrid_solver import HybridSolver, normalize_answer


VALIDATION_PROBLEMS = [
    {
        "id": "roman_1994",
        "problem": "Convert 1994 to Roman numerals.",
        "answer": "MCMXCIV",
        "category": "numeral",
    },
    {
        "id": "binary_xor",
        "problem": "Compute binary 1010 XOR 0110.",
        "answer": "1100",
        "category": "bit_manipulation",
    },
    {
        "id": "unit_cm",
        "problem": "Convert 2.5 meters to centimeters.",
        "answer": "250",
        "category": "unit_conversion",
    },
    {
        "id": "cipher_caesar",
        "problem": "Encrypt 'ABC XYZ' with a Caesar shift by 2.",
        "answer": "CDE ZAB",
        "category": "cipher",
    },
    {
        "id": "linear",
        "problem": "Solve for x: 3x + 6 = 21.",
        "answer": "5",
        "category": "equation_symbolic",
    },
    {
        "id": "arithmetic",
        "problem": "What is 15 * 23?",
        "answer": "345",
        "category": "equation_numeric",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real Nemotron local evaluation")
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--model-filename", default=DEFAULT_MODEL_FILE)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--with-model-smoke", action="store_true")
    parser.add_argument("--output", default="real_eval_report.md")
    parser.add_argument("--json-output", default="real_eval_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_audit(args)

    model = LazyRealModel(
        repo_id=args.model_repo,
        filename=args.model_filename,
        model_path=args.model_path,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    deterministic_solver = HybridSolver(use_model_fallback=False)
    rows = []
    started = time.perf_counter()
    for item in VALIDATION_PROBLEMS:
        result = deterministic_solver.solve(item["problem"])
        predicted = normalize_answer(result.answer)
        expected = normalize_answer(item["answer"])
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "expected": expected,
                "predicted": predicted,
                "correct": predicted.lower() == expected.lower(),
                "method": result.method,
                "used_model": result.used_model,
            }
        )

    model_smoke = None
    if args.with_model_smoke:
        solver = HybridSolver(llm_fn=model, use_model_fallback=True)
        smoke_problem = (
            "Use real model inference to answer: what is the next number in "
            "2, 4, 8, 16? Put the answer in \\boxed{}."
        )
        smoke_result = solver.solve(smoke_problem)
        model_smoke = {
            "problem": smoke_problem,
            "answer": smoke_result.answer,
            "method": smoke_result.method,
            "used_model": smoke_result.used_model,
            "model": model.verification_dict(),
        }

    elapsed = time.perf_counter() - started
    payload = {
        "elapsed_seconds": elapsed,
        "deterministic_accuracy": sum(1 for row in rows if row["correct"]) / len(rows),
        "rows": rows,
        "model_smoke": model_smoke,
        "model": model.verification_dict(),
    }
    Path(args.json_output).write_text(json.dumps(payload, indent=2))
    Path(args.output).write_text(render_markdown(payload))
    print(f"Wrote {args.output} and {args.json_output}")


def render_markdown(payload: dict) -> str:
    lines = [
        "# Real Nemotron Evaluation Report",
        "",
        f"- Deterministic accuracy: {payload['deterministic_accuracy']:.3f}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        f"- Model backend: {payload['model']['backend_type']}",
        f"- Model repo: {payload['model']['repo_id']}",
        f"- Model loaded: {payload['model'].get('loaded', False)}",
        "",
        "## Validation Rows",
        "",
        "| id | category | expected | predicted | correct | method |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["rows"]:
        lines.append(
            "| {id} | {category} | {expected} | {predicted} | {correct} | {method} |".format(
                **row
            )
        )
    if payload["model_smoke"]:
        lines.extend(
            [
                "",
                "## Model Smoke",
                "",
                f"- Method: {payload['model_smoke']['method']}",
                f"- Used model: {payload['model_smoke']['used_model']}",
                f"- Answer: {payload['model_smoke']['answer']}",
            ]
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
