"""Held-out grading for arithmetic exact-match and hidden code tests."""

from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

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
    harness: str = ""


@dataclass
class BlindSet:
    math: list[MathItem] = field(default_factory=list)
    code: list[CodeItem] = field(default_factory=list)
    source: str = ""
    notes: str = ""
    fallback: bool = False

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
    """Load a held-out set.

    `builtin` is the short original set. `hard` is a harder original set that
    stays on disk. `gsm8k:N`, `humaneval:N`, `mbpp:N`, and
    `mix:gsm8k=8,humaneval=4` read public Hugging Face splits and fall back
    to `hard` when the download or the datasets package is unavailable.
    """
    text = spec.strip()
    if text == "builtin":
        blind = _read_packaged("blind_set.json")
        blind.source = "builtin"
        return blind
    if text == "hard":
        blind = _read_packaged("hard_offline.json")
        blind.source = "hard-offline"
        blind.notes = "packaged multi-step math and short functions"
        return blind
    if text.startswith("mix:"):
        return _load_mix(text)
    if text.startswith("gsm8k:"):
        return _load_named("gsm8k", int(text.split(":", 1)[1] or "8"), _load_gsm8k, "math")
    if text.startswith("humaneval:"):
        return _load_named("humaneval", int(text.split(":", 1)[1] or "4"), _load_humaneval, "code")
    if text.startswith("mbpp:"):
        return _load_named("mbpp", int(text.split(":", 1)[1] or "4"), _load_mbpp, "code")
    path = Path(text)
    if not path.is_file():
        raise SystemExit(f"blind set not found: {spec}")
    blind = _from_json(json.loads(path.read_text(encoding="utf-8")))
    blind.source = str(path)
    return blind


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
            tests=[str(test) for test in row.get("tests", [])],
            harness=str(row.get("harness", "")),
        )
        for row in payload.get("code", [])
    ]
    return BlindSet(math=math, code=code)


def _read_packaged(name: str) -> BlindSet:
    path = Path(__file__).parent / "data" / name
    return _from_json(json.loads(path.read_text(encoding="utf-8")))


def _load_mix(spec: str) -> BlindSet:
    requested: dict[str, int] = {}
    for chunk in spec[4:].split(","):
        key, _, raw = chunk.partition("=")
        key = key.strip()
        if not key:
            continue
        requested[key] = int(raw or "0")
    offline = _read_packaged("hard_offline.json")
    math: list[MathItem] = []
    code: list[CodeItem] = []
    notes: list[str] = []
    fallback = False
    if requested.get("gsm8k"):
        got, used_fallback, note = _try_remote("gsm8k", requested["gsm8k"], _load_gsm8k, offline.math)
        math.extend(got)
        fallback = fallback or used_fallback
        notes.append(note)
    if requested.get("humaneval"):
        got, used_fallback, note = _try_remote(
            "humaneval", requested["humaneval"], _load_humaneval, offline.code
        )
        code.extend(got)
        fallback = fallback or used_fallback
        notes.append(note)
    if requested.get("mbpp"):
        got, used_fallback, note = _try_remote("mbpp", requested["mbpp"], _load_mbpp, offline.code)
        code.extend(got)
        fallback = fallback or used_fallback
        notes.append(note)
    if not math and not code:
        raise SystemExit(f"mix spec produced no items: {spec}")
    return BlindSet(
        math=math,
        code=code,
        source=spec,
        notes="; ".join(notes),
        fallback=fallback,
    )


def _load_named(name: str, limit: int, loader, domain: str) -> BlindSet:
    offline = _read_packaged("hard_offline.json")
    pool = offline.math if domain == "math" else offline.code
    got, used_fallback, note = _try_remote(name, limit, loader, pool)
    if domain == "math":
        return BlindSet(math=got, source=f"{name}:{limit}", notes=note, fallback=used_fallback)
    return BlindSet(code=got, source=f"{name}:{limit}", notes=note, fallback=used_fallback)


def _try_remote(name: str, limit: int, loader, offline_pool: list):
    try:
        items = loader(limit)
        if not items:
            raise RuntimeError("dataset returned no rows")
        return items, False, f"{name}[:{len(items)}] from Hugging Face"
    except Exception as exc:
        logger.warning("%s download failed (%s); using the offline hard set", name, exc)
        items = list(offline_pool[:limit])
        return items, True, f"{name} unavailable ({type(exc).__name__}); offline hard set"


def gsm8k_answer(text: str) -> str:
    raw = str(text).split("####")[-1].strip().replace(",", "")
    return normalize_number(raw)


def _load_gsm8k(limit: int) -> list[MathItem]:
    dataset = _hf_split("openai/gsm8k", "main", "test")
    items: list[MathItem] = []
    for index, row in enumerate(dataset):
        if index >= limit:
            break
        items.append(
            MathItem(
                id=f"gsm8k-{index}",
                question=str(row["question"]),
                answer=gsm8k_answer(row["answer"]),
            )
        )
    return items


def humaneval_to_item(row: dict, index: int) -> CodeItem:
    entry = str(row["entry_point"])
    test = str(row["test"]).rstrip()
    harness = test + f"\ncheck({entry})\n"
    task = str(row.get("task_id", f"humaneval-{index}")).replace("/", "-")
    return CodeItem(
        id=task,
        prompt=str(row["prompt"]).rstrip() + "\n",
        entry=entry,
        tests=[],
        harness=harness,
    )


def _load_humaneval(limit: int) -> list[CodeItem]:
    dataset = _hf_split("openai/openai_humaneval", None, "test")
    return [humaneval_to_item(row, index) for index, row in enumerate(dataset) if index < limit]


def mbpp_to_item(row: dict, index: int) -> CodeItem:
    code = str(row.get("code", ""))
    entry, signature = _first_signature(code)
    description = str(row.get("prompt") or row.get("text") or "").strip()
    prompt = description
    if signature:
        prompt = f"{description}\nImplement this function and nothing else:\n{signature}"
    setup = str(row.get("test_setup_code") or "").strip()
    asserts = [str(line).strip() for line in row.get("test_list", []) if str(line).strip()]
    harness = (setup + "\n" if setup else "") + "\n".join(asserts) + "\n"
    return CodeItem(
        id=f"mbpp-{row.get('task_id', index)}",
        prompt=prompt.strip() + "\n",
        entry=entry,
        tests=asserts,
        harness=harness,
    )


def _load_mbpp(limit: int) -> list[CodeItem]:
    try:
        dataset = _hf_split("google-research-datasets/mbpp", "sanitized", "test")
    except Exception:
        dataset = _hf_split("google-research-datasets/mbpp", "full", "test")
    return [mbpp_to_item(row, index) for index, row in enumerate(dataset) if index < limit]


def _hf_split(path: str, name: str | None, split: str):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("install the datasets extra: pip install 'rsi-loop[datasets]'") from exc
    if name:
        return load_dataset(path, name, split=split)
    return load_dataset(path, split=split)


def _first_signature(code: str) -> tuple[str, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "solution", ""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = []
            positional = list(node.args.args)
            for arg in positional:
                args.append(arg.arg)
            rendered = ", ".join(args)
            return node.name, f"def {node.name}({rendered}):"
    return "solution", ""


_SAFE_IMPORT_ROOTS = {"typing", "math", "collections", "functools", "itertools", "re", "string", "statistics"}


def safe_preamble(prompt: str) -> str:
    """Keep standard-library imports that HumanEval-style headers need."""
    kept: list[str] = []
    for line in prompt.splitlines():
        text = line.strip()
        if text.startswith("import "):
            names = []
            for chunk in text[len("import ") :].split(","):
                names.append(chunk.strip().split()[0].split(".")[0])
            if names and all(name in _SAFE_IMPORT_ROOTS for name in names):
                kept.append(text)
        elif text.startswith("from "):
            parts = text.split()
            if len(parts) >= 2 and parts[1].split(".")[0] in _SAFE_IMPORT_ROOTS:
                kept.append(text)
    return "\n".join(kept)


def resolve_function(completion: str, item: CodeItem) -> str | None:
    """Pull the graded function out of a completion.

    HumanEval-style prompts already contain the header. If the model only
    writes the body, stitch it back onto that header before parsing.
    """
    found = extract_function(completion, item.entry)
    if found is not None:
        return found
    if f"def {item.entry}" not in item.prompt:
        return None
    body = completion if completion.endswith("\n") else completion + "\n"
    stitched = item.prompt.rstrip() + "\n" + body
    return extract_function(stitched, item.entry)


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
        function = resolve_function(completion, problem)
        correct = False
        if function is not None:
            tail = problem.harness if problem.harness else "\n".join(problem.tests) + "\n"
            preamble = safe_preamble(problem.prompt)
            source = (preamble + "\n" if preamble else "") + function + "\n" + tail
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
