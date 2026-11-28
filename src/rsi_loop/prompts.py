"""Prompt text for proposal, solving, and held-out evaluation.

A short formatting demonstration is included so small instruction models
emit a parseable answer line. The demonstration is not a labeled target
for the problem the model is asked to solve.
"""

from __future__ import annotations


def propose_math() -> str:
    return (
        "Write one grade-school word problem that needs two arithmetic steps "
        "and has a single integer answer.\n"
        "Reply with exactly one line and do not solve it:\n"
        "PROBLEM: <question>\n"
    )


def solve_math(problem: str) -> str:
    return (
        "Solve the problem with short numbered steps.\n"
        "The last line must be FINAL: <integer> and nothing after it.\n"
        f"Problem: {problem}\n"
    )


def propose_code() -> str:
    return (
        "Invent one tiny pure-Python function a beginner could write in a few lines.\n"
        "Reply in exactly this form and do not write a body or tests:\n"
        "NAME: <snake_case_name>\n"
        "SPEC: <one sentence describing the return value>\n"
        "SIGNATURE: def <name>(...):\n"
    )


def write_tests(name: str, signature: str, spec: str) -> str:
    return (
        "Write two or three Python assert statements for the function below.\n"
        "Use literal arguments only. Do not define the function and do not import anything.\n"
        f"NAME: {name}\n"
        f"SIGNATURE: {signature}\n"
        f"SPEC: {spec}\n"
        "Reply with assert lines only.\n"
    )


def implement(name: str, signature: str, spec: str) -> str:
    return (
        "Implement the function. Reply with only a single Python function definition.\n"
        f"NAME: {name}\n"
        f"SIGNATURE: {signature}\n"
        f"SPEC: {spec}\n"
    )


def eval_math(question: str) -> str:
    return (
        "Solve the grade-school word problem with short numbered steps.\n"
        "The last line must be FINAL: <integer> and nothing after it.\n"
        f"Problem: {question}\n"
    )


def eval_code(prompt: str) -> str:
    return (
        "Write only the Python function described below. Do not include tests or examples.\n"
        f"{prompt}\n"
    )
