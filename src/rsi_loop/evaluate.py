"""Held-out grading for arithmetic exact-match and hidden code tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from rsi_loop.parsing import extract_answer, extract_function, normalize_number
from rsi_loop.prompts import eval_code, eval_math
from rsi_loop.sandbox import run_python


class Completer(Protocol):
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
        """Return n completions of prompt."""


@dataclass
class MathItem:
    id: str
    question: str
    answer: str


@dataclass
class CodeItem:
    id: str
    prompt: str
    entry: str
    tests: list[str]


@dataclass
class BlindSet:
    math: list[MathItem] = field(default_factory=list)
    code: list[CodeItem] = field(default_factory=list)

    def protected_texts(self) -> list[str]:
        texts = [item.question for item in self.math]
        texts.extend(item.prompt for item in self.code)
        return texts


@dataclass
class ItemResult:
    id: str
    domain: str
    correct: bool
    prediction: str
    gold: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "domain": self.domain,
            "correct": self.correct,
            "prediction": self.prediction[:500],
            "gold": self.gold,
        }


@dataclass
class Score:
    math_correct: int
    math_total: int
    code_correct: int
    code_total: int
    items: list[ItemResult]

    @property
    def math_accuracy(self) -> float:
        if self.math_total == 0:
            return 0.0
        return self.math_correct / self.math_total

    @property
    def code_accuracy(self) -> float:
        if self.code_total == 0:
            return 0.0
        return self.code_correct / self.code_total

    @property
    def combined_accuracy(self) -> float:
        """Unweighted mean of the domain accuracies that have items."""
        parts: list[float] = []
        if self.math_total:
            parts.append(self.math_accuracy)
        if self.code_total:
            parts.append(self.code_accuracy)
        if not parts:
            return 0.0
        return sum(parts) / len(parts)

    def to_dict(self) -> dict[str, object]:
        return {
            "math_correct": self.math_correct,
            "math_total": self.math_total,
            "math_accuracy": self.math_accuracy,
            "code_correct": self.code_correct,
            "code_total": self.code_total,
            "code_accuracy": self.code_accuracy,
            "combined_accuracy": self.combined_accuracy,
            "items": [item.to_dict() for item in self.items],
        }


def load_blind_set(spec: str) -> BlindSet:
    if spec == "builtin":
        path = Path(__file__).parent / "data" / "blind_set.json"
        return _from_json(json.loads(path.read_text(encoding="utf-8")))
    if spec.startswith("gsm8k:"):
        limit = int(spec.split(":", 1)[1] or "50")
        return BlindSet(math=_load_gsm8k(limit))
    path = Path(spec)
    if not path.is_file():
        raise SystemExit(f"blind set not found: {spec}")
    return _from_json(json.loads(path.read_text(encoding="utf-8")))


def _from_json(payload: dict) -> BlindSet:
    math = [
        MathItem(
            id=str(row["id"]),
            question=str(row["question"]),
            answer=normalize_number(str(row["answer"])),
        )
        for row in payload.get("math", [])
    ]
    code = [
        CodeItem(
            id=str(row["id"]),
            prompt=str(row["prompt"]),
            entry=str(row["entry"]),
            tests=[str(test) for test in row["tests"]],
        )
        for row in payload.get("code", [])
    ]
    return BlindSet(math=math, code=code)


def _load_gsm8k(limit: int) -> list[MathItem]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "GSM8K loading needs the datasets extra: pip install 'rsi-loop[datasets]'"
        ) from exc
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    items: list[MathItem] = []
    for index, row in enumerate(dataset):
        if index >= limit:
            break
        raw = str(row["answer"]).split("####")[-1].strip().replace(",", "")
        items.append(
            MathItem(
                id=f"gsm8k-{index}",
                question=str(row["question"]),
                answer=normalize_number(raw),
            )
        )
    return items


def grade(
    completer: Completer,
    blind: BlindSet,
    *,
    max_new_tokens: int,
    seed: int,
    sandbox_timeout_s: float,
    sandbox_memory_mb: int,
) -> Score:
    """Greedy one-shot grading. The model never sees the answer or the tests."""
    items: list[ItemResult] = []
    math_correct = 0
    for offset, problem in enumerate(blind.math):
        completion = completer.generate(
            eval_math(problem.question),
            n=1,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
            seed=seed + offset,
            kind="eval_math",
        )[0]
        predicted = extract_answer(completion) or ""
        correct = predicted == problem.answer
        math_correct += int(correct)
        items.append(
            ItemResult(
                id=problem.id,
                domain="math",
                correct=correct,
                prediction=completion.strip(),
                gold=problem.answer,
            )
        )
    code_correct = 0
    for offset, problem in enumerate(blind.code):
        completion = completer.generate(
            eval_code(problem.prompt),
            n=1,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
            seed=seed + 1000 + offset,
            kind="eval_code",
        )[0]
        function = extract_function(completion, problem.entry)
        correct = False
        if function is not None:
            source = function + "\n" + "\n".join(problem.tests) + "\n"
            result = run_python(
                source,
                timeout_s=sandbox_timeout_s,
                memory_mb=sandbox_memory_mb,
            )
            correct = result.ok
        code_correct += int(correct)
        items.append(
            ItemResult(
                id=problem.id,
                domain="code",
                correct=correct,
                prediction=completion.strip(),
                gold=problem.entry,
            )
        )
    return Score(
        math_correct=math_correct,
        math_total=len(blind.math),
        code_correct=code_correct,
        code_total=len(blind.code),
        items=items,
    )
