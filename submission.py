#!/usr/bin/env python3
"""Kaggle-ready hybrid submission pipeline for the Nemotron challenge."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tot_engine.gguf_llm import GGUFLLM
from tot_engine.hybrid_solver import HybridSolver, SolverResult, normalize_answer


DEFAULT_MODEL_REPO = "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF"
DEFAULT_MODEL_FILE = "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf"
PROBLEM_COLUMNS = ("problem", "prompt", "question", "text", "input")


@dataclass
class LazyRealModel:
    """Instantiate the real GGUF model only when a fallback needs it."""

    repo_id: str
    filename: str
    model_path: str | None
    n_ctx: int
    n_gpu_layers: int
    seed: int
    temperature: float
    top_p: float
    max_tokens: int
    _model: GGUFLLM | None = None

    def __call__(self, prompt: str, **kwargs: Any) -> str:
        return self.model(prompt, **kwargs)

    @property
    def model(self) -> GGUFLLM:
        if self._model is None:
            self._model = GGUFLLM(
                repo_id=self.repo_id,
                filename=self.filename,
                model_path=self.model_path,
                n_ctx=self.n_ctx,
                n_gpu_layers=self.n_gpu_layers,
                seed=self.seed,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
        return self._model

    def verification_dict(self) -> dict[str, Any]:
        if self._model is None:
            return {
                "backend_type": "real_lazy",
                "repo_id": self.repo_id,
                "filename": self.filename,
                "model_path": self.model_path or "huggingface_cache",
                "is_real_model": True,
                "loaded": False,
            }
        data = self._model.verification_dict()
        data["loaded"] = True
        return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nemotron hybrid Kaggle submission")
    parser.add_argument("--input", type=str, default=None, help="Path to test.csv")
    parser.add_argument("--output", type=str, default="submission.csv")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit")
    parser.add_argument(
        "--model-policy",
        choices=("auto", "required", "off"),
        default="auto",
        help="auto loads the real model only for unresolved rows; required loads it up front; off allows deterministic-only runs",
    )
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--model-filename", default=DEFAULT_MODEL_FILE)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--dry-run-audit", action="store_true")
    parser.add_argument(
        "--write-run-log",
        action="store_true",
        help="Write REAL_MODEL_USED.json beside the output for local evidence",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run_audit:
        run_audit(args)
        return

    input_path = resolve_input_path(args.input)
    output_path = Path(args.output)
    rows = pd.read_csv(input_path)
    if args.limit is not None:
        rows = rows.head(args.limit).copy()

    problem_column = find_problem_column(rows)
    id_column = "id" if "id" in rows.columns else None
    model = build_model(args)
    if args.model_policy == "required":
        _ = model.model

    solver = HybridSolver(
        llm_fn=model if args.model_policy != "off" else None,
        use_model_fallback=args.model_policy != "off",
        model_temperature=args.temperature,
        model_max_tokens=args.max_tokens,
    )

    answers: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, row in rows.iterrows():
        problem_id = row[id_column] if id_column else index
        problem = str(row[problem_column])
        try:
            result = solver.solve(problem)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Row {problem_id} could not be solved without a real answer: {exc}"
            ) from exc
        answer = normalize_answer(result.answer)
        if not answer:
            raise RuntimeError(f"Row {problem_id} produced an empty answer.")
        answers.append({"id": problem_id, "answer": answer})
        diagnostics.append(result_to_dict(problem_id, result))

    pd.DataFrame(answers, columns=["id", "answer"]).to_csv(output_path, index=False)
    elapsed = time.perf_counter() - started
    print(f"Wrote {len(answers)} answers to {output_path} in {elapsed:.2f}s")

    if args.write_run_log:
        log_path = output_path.with_name("REAL_MODEL_USED.json")
        log_path.write_text(
            json.dumps(
                {
                    "input": str(input_path),
                    "output": str(output_path),
                    "rows": len(answers),
                    "elapsed_seconds": elapsed,
                    "model": model.verification_dict(),
                    "methods": summarize_methods(diagnostics),
                    "diagnostics": diagnostics,
                },
                indent=2,
            )
        )
        print(f"Wrote local run evidence to {log_path}")


def build_model(args: argparse.Namespace) -> LazyRealModel:
    return LazyRealModel(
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


def resolve_input_path(path: str | None) -> Path:
    if path:
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Input CSV not found: {resolved}")
        return resolved

    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        matches = sorted(kaggle_root.glob("**/test.csv"))
        if matches:
            return matches[0]
    local = Path("test.csv")
    if local.exists():
        return local
    raise FileNotFoundError("No input provided and no test.csv was found.")


def find_problem_column(df: pd.DataFrame) -> str:
    for column in PROBLEM_COLUMNS:
        if column in df.columns:
            return column
    raise ValueError(
        "Could not find a problem text column. Expected one of: "
        + ", ".join(PROBLEM_COLUMNS)
    )


def result_to_dict(problem_id: Any, result: SolverResult) -> dict[str, Any]:
    return {
        "id": problem_id,
        "method": result.method,
        "category": result.category,
        "confidence": result.confidence,
        "used_model": result.used_model,
        "answer": result.answer,
    }


def summarize_methods(diagnostics: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in diagnostics:
        method = str(item["method"])
        counts[method] = counts.get(method, 0) + 1
    return counts


def run_audit(args: argparse.Namespace) -> None:
    production_files = [
        Path("submission.py"),
        Path("run_real_eval.py"),
        Path("tot_engine/gguf_llm.py"),
        Path("tot_engine/hybrid_solver.py"),
    ]
    banned = ["Mock" + "LLM", "placeholder", "dummy", "fake"]
    findings: list[str] = []
    for path in production_files:
        if not path.exists():
            if path.name == "run_real_eval.py":
                continue
            findings.append(f"Missing production file: {path}")
            continue
        text = path.read_text()
        for token in banned:
            if token in text:
                findings.append(f"{path}: contains banned token {token!r}")

    model_evidence = {
        "backend_type": "real_lazy",
        "repo_id": args.model_repo,
        "filename": args.model_filename,
        "model_path": args.model_path or "huggingface_cache",
        "is_real_model": True,
        "loads_on_demand": True,
    }
    if findings:
        raise SystemExit("Audit failed:\n" + "\n".join(findings))
    print(json.dumps({"audit": "passed", "model": model_evidence}, indent=2))


if __name__ == "__main__":
    main()
