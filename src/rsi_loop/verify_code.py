"""Check model-written functions against model-written tests.

Tests are produced from the specification alone, then run in the sandbox.
A suite is rejected when a stub that returns None still passes, because
those tests do not constrain the function.
"""

from __future__ import annotations

from rsi_loop.parsing import extract_asserts, extract_function
from rsi_loop.sandbox import SandboxResult, run_python


def stub_source(name: str, signature: str) -> str:
    header = signature.strip()
    if not header.endswith(":"):
        header = f"def {name}(*args, **kwargs):"
    return header + "\n    return None\n"


def program(function_source: str, asserts: list[str]) -> str:
    body = function_source.rstrip() + "\n\n" + "\n".join(asserts) + "\n"
    return body


def run_suite(
    function_source: str,
    asserts: list[str],
    *,
    timeout_s: float,
    memory_mb: int,
) -> SandboxResult:
    return run_python(
        program(function_source, asserts),
        timeout_s=timeout_s,
        memory_mb=memory_mb,
    )


def select_solutions(
    name: str,
    signature: str,
    raw_tests: str,
    raw_solutions: list[str],
    *,
    timeout_s: float,
    memory_mb: int,
    limit: int,
) -> tuple[list[str], list[str]]:
    """Return (assert lines, passing function sources).

    Both lists are empty when the tests are missing, unsafe, or vacuous.
    """
    asserts = extract_asserts(raw_tests, name)
    if not asserts:
        return [], []
    stub = run_suite(
        stub_source(name, signature),
        asserts,
        timeout_s=timeout_s,
        memory_mb=memory_mb,
    )
    if stub.ok:
        return [], []
    passing: list[str] = []
    seen: set[str] = set()
    for raw in raw_solutions:
        function = extract_function(raw, name)
        if function is None or function in seen:
            continue
        result = run_suite(function, asserts, timeout_s=timeout_s, memory_mb=memory_mb)
        if not result.ok:
            continue
        seen.add(function)
        passing.append(function)
        if len(passing) >= limit:
            break
    if not passing:
        return [], []
    return asserts, passing
