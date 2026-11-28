"""Scripted stand-in used by --dry-run.

The stand-in emits parseable problems and solutions so verification, the
sandbox, filtering, and the keep/rollback gate all run. It is not a language
model and its scores are not measurements of one. Level 1 answers the blind
math items; every other level does not. Code answers never pass. That pattern
makes generation 1 a keep and generation 2 a rollback when the loop starts
from level 0.
"""

from __future__ import annotations

import re
from pathlib import Path

from rsi_loop.evaluate import BlindSet
from rsi_loop.filter import Example


def _function_name(prompt: str) -> str:
    match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prompt)
    if match is None:
        raise RuntimeError("dry-run prompt did not include a function signature")
    return match.group(1)


class DrySession:
    def __init__(self, blind: BlindSet) -> None:
        self.blind = blind
        self.level = 0
        self.accepted_level = 0
        self.tick = 0
        self.accepted_dir: Path | None = None

    def generate(
        self,
        prompt: str,
        *,
        n: int,
        temperature: float,
        max_new_tokens: int,
        seed: int,
        kind: str,
    ) -> list[str]:
        del temperature, max_new_tokens, seed
        text = self._one(prompt, kind)
        return [text for _ in range(n)]

    def _one(self, prompt: str, kind: str) -> str:
        if kind == "propose_math":
            self.tick += 1
            return f"PROBLEM: What is {self.tick} + 40?"
        if kind == "solve_math":
            return "Counted the two numbers.\nFINAL: 1"
        if kind == "propose_code":
            self.tick += 1
            name = f"inc_{self.tick}"
            return (
                f"NAME: {name}\n"
                "SPEC: Return the input integer plus one.\n"
                f"SIGNATURE: def {name}(n):\n"
            )
        if kind == "write_tests":
            name = _function_name(prompt)
            return f"assert {name}(1) == 2\nassert {name}(4) == 5\n"
        if kind == "implement":
            name = _function_name(prompt)
            return f"def {name}(n):\n    return n + 1\n"
        if kind == "eval_math":
            if self.level == 1:
                return self._math_answer(prompt)
            return "FINAL: 0"
        if kind == "eval_code":
            return "def not_the_function(n):\n    return 0\n"
        raise ValueError(f"unknown generation kind: {kind}")

    def _math_answer(self, prompt: str) -> str:
        for item in self.blind.math:
            if item.question in prompt:
                return f"FINAL: {item.answer}"
        return "FINAL: 0"

    def finetune(self, examples: list[Example], out_dir: Path) -> dict:
        self.level = self.accepted_level + 1
        out_dir.mkdir(parents=True, exist_ok=True)
        return {
            "steps": len(examples),
            "examples": len(examples),
            "mean_loss": 1.0 / self.level,
            "first_loss": 1.0,
            "last_loss": 0.5,
            "trainable_params": 0,
            "lora_checksum_before": float(self.accepted_level),
            "lora_checksum_after": float(self.level),
        }

    def commit(self, path: Path) -> None:
        self.accepted_level = self.level
        self.accepted_dir = Path(path)

    def rollback(self) -> None:
        self.level = self.accepted_level
