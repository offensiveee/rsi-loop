"""Drop duplicate solutions, repeated problems, and anything in the blind set."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path


def normalize_text(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return collapsed


def fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:16]


@dataclass
class Example:
    domain: str
    problem: str
    prompt: str
    completion: str
    consensus: str

    def to_dict(self) -> dict[str, str]:
        return {
            "domain": self.domain,
            "problem": self.problem,
            "prompt": self.prompt,
            "completion": self.completion,
            "consensus": self.consensus,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, str]) -> "Example":
        return cls(
            domain=payload["domain"],
            problem=payload["problem"],
            prompt=payload["prompt"],
            completion=payload["completion"],
            consensus=payload.get("consensus", ""),
        )


class SeenStore:
    """Problems already used for training, plus the held-out questions."""

    def __init__(self, blind_texts: list[str] | None = None) -> None:
        self.problems: set[str] = set()
        self.examples: set[str] = set()
        self.attempted: set[str] = set()
        self.blind: set[str] = {fingerprint(text) for text in (blind_texts or [])}

    def remember(self, problem: str) -> None:
        """Mark a proposed problem so later generations do not repeat it."""
        self.attempted.add(fingerprint(problem))

    def blocked_problem(self, problem: str) -> bool:
        key = fingerprint(problem)
        return key in self.problems or key in self.blind or key in self.attempted

    def filter_new(self, examples: list[Example]) -> list[Example]:
        """Keep examples whose problem was not trained or held out before.

        Several distinct solutions of a problem that is new *this* generation
        are all eligible. Exact duplicate completions are removed.
        """
        fresh: list[Example] = []
        batch_examples: set[str] = set()
        for example in examples:
            problem_key = fingerprint(example.problem)
            example_key = fingerprint(example.problem + "\n" + example.completion)
            if problem_key in self.problems or problem_key in self.blind:
                continue
            if example_key in self.examples or example_key in batch_examples:
                continue
            batch_examples.add(example_key)
            fresh.append(example)
        for example in fresh:
            self.problems.add(fingerprint(example.problem))
            self.examples.add(fingerprint(example.problem + "\n" + example.completion))
        return fresh

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "problems": sorted(self.problems),
                    "examples": sorted(self.examples),
                    "attempted": sorted(self.attempted),
                    "blind": sorted(self.blind),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path, blind_texts: list[str]) -> "SeenStore":
        store = cls(blind_texts)
        if not path.exists():
            return store
        payload = json.loads(path.read_text(encoding="utf-8"))
        store.problems = set(payload.get("problems", []))
        store.examples = set(payload.get("examples", []))
        store.attempted = set(payload.get("attempted", []))
        return store
