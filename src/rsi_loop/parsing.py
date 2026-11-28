"""Extract problems, numeric answers, and function definitions from model text."""

from __future__ import annotations

import ast
import re

_FINAL = re.compile(r"FINAL:\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*([-+]?\d+(?:\.\d+)?)\s*\}")
_ANSWER = re.compile(
    r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*([-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_PROBLEM = re.compile(r"PROBLEM:\s*(.+)", re.IGNORECASE)
_NAME = re.compile(r"^NAME:\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", re.MULTILINE)
_SPEC = re.compile(r"^SPEC:\s*(.+)$", re.MULTILINE)
_SIGNATURE = re.compile(r"^SIGNATURE:\s*(def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(.*\)\s*:)\s*$", re.MULTILINE)
_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

BANNED_CALLS = {
    "eval",
    "exec",
    "open",
    "__import__",
    "compile",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
}


def normalize_number(raw: str) -> str:
    """Canonical decimal form so 4, +4, and 4.0 compare equal."""
    text = raw.strip()
    if re.fullmatch(r"[-+]?\d+", text):
        return str(int(text))
    if re.fullmatch(r"[-+]?\d+\.\d+", text):
        value = float(text)
        if value.is_integer():
            return str(int(value))
        return format(value, "f").rstrip("0").rstrip(".")
    return text


def extract_answer(text: str) -> str | None:
    """Pull a final number, preferring an explicit FINAL line."""
    for pattern in (_FINAL, _BOXED, _ANSWER):
        found = pattern.findall(text)
        if found:
            return normalize_number(found[-1])
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    if not numbers:
        return None
    return normalize_number(numbers[-1])


def parse_math_problem(text: str) -> str | None:
    """Pull a question, preferring a PROBLEM: line.

    Small models often skip the label and emit the question by itself.
    """
    match = _PROBLEM.search(text)
    if match is not None:
        question = _clean_question(match.group(1))
        if question is not None:
            return question
    for line in text.splitlines():
        question = _clean_question(line)
        if question is None:
            continue
        lowered = question.lower()
        if "?" in question or lowered.startswith(("what ", "how many", "how much")):
            return question
    return None


def _clean_question(line: str) -> str | None:
    question = line.strip().strip('"').strip()
    question = re.sub(r"^(problem|question)\s*:\s*", "", question, flags=re.IGNORECASE)
    if len(question) < 8 or len(question) > 240:
        return None
    if question.startswith("<") or "do not include" in question.lower():
        return None
    return question


def parse_code_proposal(text: str) -> tuple[str, str, str] | None:
    name = _NAME.search(text)
    spec = _SPEC.search(text)
    signature = _SIGNATURE.search(text)
    if not name or not spec or not signature:
        return None
    fn_name = name.group(1)
    sig = signature.group(1).strip()
    declared = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", sig)
    if declared is None or declared.group(1) != fn_name:
        return None
    description = spec.group(1).strip()
    if len(description) < 8:
        return None
    return fn_name, description, sig


def _code_body(text: str) -> str:
    fenced = _FENCE.findall(text)
    if fenced:
        return max(fenced, key=len)
    return text


def extract_function(text: str, name: str) -> str | None:
    """Return only the last top-level function with this name, or None."""
    source = _code_body(text)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    found: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            found = node
    if found is None:
        return None
    if not _function_is_safe(found):
        return None
    return ast.unparse(found) + "\n"


def _function_is_safe(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            return False
        if isinstance(node, ast.Call):
            callee = node.func
            if isinstance(callee, ast.Name) and callee.id in BANNED_CALLS:
                return False
            if isinstance(callee, ast.Attribute) and callee.attr in BANNED_CALLS:
                return False
    return True


def extract_asserts(text: str, name: str) -> list[str] | None:
    """Keep standalone assert lines that call the target function."""
    asserts: list[str] = []
    for raw in _code_body(text).splitlines():
        line = raw.strip()
        if not line.startswith("assert ") or name not in line:
            continue
        if not _assert_is_safe(line):
            continue
        asserts.append(line)
    unique: list[str] = []
    for line in asserts:
        if line not in unique:
            unique.append(line)
    if len(unique) < 2:
        return None
    return unique[:5]


def _assert_is_safe(line: str) -> bool:
    lowered = line.lower()
    if any(token in lowered for token in (";", "__", "import", "open", "exec", "eval", "lambda")):
        return False
    try:
        tree = ast.parse(line)
    except SyntaxError:
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return False
    return True
