"""Real GGUF-backed Nemotron inference wrapper.

This module is intentionally production-facing: it downloads or locates a
real GGUF artifact and exposes a callable interface compatible with the
existing Tree-of-Thought engine and the Kaggle submission pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

logger = logging.getLogger("tot_engine")


DEFAULT_NEMOTRON_SYSTEM_PROMPT = (
    "You are NVIDIA Nemotron solving reasoning benchmark tasks. "
    "Think carefully, use concise verifiable reasoning, and put only the "
    "final answer inside \\boxed{...}. {'reasoning': True}"
)


@dataclass(frozen=True)
class ModelVerification:
    """Evidence that a real local model artifact backs inference."""

    backend_type: str
    repo_id: str
    filename: str
    model_path: str
    model_bytes: int
    is_real_model: bool


class GGUFLLM:
    """LLM wrapper for local GGUF models using llama-cpp-python."""

    def __init__(
        self,
        repo_id: str = "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
        filename: str = "NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf",
        model_path: str | None = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        seed: int = 42,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 512,
        system_prompt: str = DEFAULT_NEMOTRON_SYSTEM_PROMPT,
        download: bool = True,
        min_model_bytes: int = 100_000_000,
        verbose: bool = False,
    ):
        self.repo_id = repo_id
        self.filename = filename
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.backend_type = "real"
        self.min_model_bytes = min_model_bytes

        if model_path:
            resolved_path = Path(model_path).expanduser().resolve()
        elif download:
            logger.info("Downloading/Locating model %s from %s", filename, repo_id)
            resolved_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
        else:
            raise ValueError("Provide model_path or set download=True for GGUFLLM")

        self.model_path = str(resolved_path)
        self.verification = self.verify_model()

        logger.info(f"Initializing Llama engine with model: {self.model_path}")
        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            seed=seed,
            verbose=verbose,
        )

    def __call__(self, prompt: str, **kwargs) -> str:
        """Generate text based on a prompt."""
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        top_p = kwargs.get("top_p", self.top_p)
        stop = kwargs.get(
            "stop",
            [
                "<|endoftext|>",
                "<|eot_id|>",
                "<|im_end|>",
                "\nUser:",
                "\nSystem:",
            ],
        )
        system_prompt = kwargs.get("system_prompt", self.system_prompt)
        formatted_prompt = self.format_prompt(prompt, system_prompt=system_prompt)

        output = self.llm(
            formatted_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            echo=False,
        )

        text = output["choices"][0]["text"].strip()
        return text

    def format_prompt(self, prompt: str, system_prompt: str | None = None) -> str:
        """Wrap raw prompts in a simple llama.cpp-compatible chat format."""
        prompt = prompt.strip()
        if prompt.startswith(("System:", "<|im_start|>", "<s>")):
            return prompt

        system = (system_prompt or self.system_prompt).strip()
        return f"System: {system}\n\nUser: {prompt}\n\nAssistant:"

    def verify_model(self) -> ModelVerification:
        """Validate that the backend points at a non-trivial real GGUF file."""
        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(f"GGUF model file does not exist: {path}")
        model_bytes = path.stat().st_size
        is_real = path.suffix == ".gguf" and model_bytes >= self.min_model_bytes
        if not is_real:
            raise ValueError(
                "Resolved model file is too small or not a GGUF artifact: "
                f"{path} ({model_bytes} bytes)"
            )
        return ModelVerification(
            backend_type=self.backend_type,
            repo_id=self.repo_id,
            filename=self.filename,
            model_path=str(path),
            model_bytes=model_bytes,
            is_real_model=True,
        )

    def verification_dict(self) -> dict[str, Any]:
        """Return JSON-serializable model verification evidence."""
        return {
            "backend_type": self.verification.backend_type,
            "repo_id": self.verification.repo_id,
            "filename": self.verification.filename,
            "model_path": self.verification.model_path,
            "model_bytes": self.verification.model_bytes,
            "is_real_model": self.verification.is_real_model,
        }
