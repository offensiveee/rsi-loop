"""Run configuration loaded from a YAML file and CLI overrides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class RunConfig:
    """Everything the loop needs, with defaults sized for a CPU smoke run."""

    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    generations: int = 2
    math_problems_per_gen: int = 2
    code_problems_per_gen: int = 1
    samples_per_problem: int = 3
    min_votes: int = 2
    max_solutions_kept: int = 2
    propose_attempts_factor: int = 3
    max_new_tokens: int = 128
    eval_max_new_tokens: int = 0
    temperature: float = 0.7
    top_p: float = 0.95
    seed: int = 17
    device: str = "auto"
    dtype: str = "auto"
    backend: str = "hf"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    train_lr: float = 2e-4
    train_max_steps: int = 20
    train_batch_size: int = 1
    max_seq_length: int = 256
    sandbox_timeout_s: float = 2.0
    sandbox_memory_mb: int = 512
    output_dir: str = "results/run"
    blind_set: str = "builtin"
    min_delta: float = 0.0
    dry_run: bool = False
    trust_remote_code: bool = False
    vllm_gpu_memory_utilization: float = 0.85

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _known_fields() -> set[str]:
    return {item.name for item in fields(RunConfig)}


def config_from_mapping(data: dict[str, Any] | None) -> RunConfig:
    raw = dict(data or {})
    unknown = sorted(set(raw) - _known_fields())
    if unknown:
        raise SystemExit(f"unknown config keys: {', '.join(unknown)}")
    return RunConfig(**raw)


def load_config(path: Path | None, overrides: dict[str, Any]) -> RunConfig:
    """Load YAML, then apply only the overrides whose value is not None."""
    payload: dict[str, Any] = {}
    if path is not None:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise SystemExit(f"config file must be a mapping: {path}")
        payload.update(loaded)
    for key, value in overrides.items():
        if value is not None:
            payload[key] = value
    return config_from_mapping(payload)


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(requested: str, device: str):
    import torch

    if requested == "auto":
        if device == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if device == "cuda":
            return torch.float16
        return torch.float32
    table = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if requested not in table:
        raise SystemExit(f"unknown dtype {requested!r}; choose auto, float32, float16, or bfloat16")
    return table[requested]
