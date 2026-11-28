"""One recursive self-improvement run."""

from __future__ import annotations

import json
import logging
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from rsi_loop.config import RunConfig
from rsi_loop.evaluate import BlindSet, Score, grade
from rsi_loop.filter import Example, SeenStore
from rsi_loop.parsing import parse_code_proposal, parse_math_problem
from rsi_loop.plotting import render_charts, write_experiment_log
from rsi_loop.prompts import implement, propose_code, propose_math, solve_math, write_tests
from rsi_loop.verify_code import select_solutions
from rsi_loop.verify_math import agreeing_completions, majority_answer

logger = logging.getLogger(__name__)

CSV_FIELDS = [
    "generation",
    "decision",
    "math_correct",
    "math_total",
    "math_accuracy",
    "code_correct",
    "code_total",
    "code_accuracy",
    "combined_accuracy",
    "proposed_math",
    "proposed_code",
    "verified",
    "fresh",
    "samples_drawn",
    "rejected",
    "trained",
    "train_steps",
    "train_loss",
    "checkpoint",
    "accepted_checkpoint",
    "seconds",
]


@dataclass
class CodeTask:
    name: str
    spec: str
    signature: str

    @property
    def problem(self) -> str:
        return f"{self.name}: {self.spec}"


def run_loop(config: RunConfig, session, blind: BlindSet, out_dir: Path) -> list[dict]:
    """Run baseline grading and `config.generations` propose-verify-train cycles."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(config.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    _write_json(
        out_dir / "blind_set.json",
        {
            "source": blind.source or config.blind_set,
            "notes": blind.notes,
            "fallback": blind.fallback,
            "math": [{"id": item.id, "question": item.question, "answer": item.answer} for item in blind.math],
            "code": [{"id": item.id, "entry": item.entry} for item in blind.code],
        },
    )
    seen = SeenStore(blind.protected_texts())
    rows: list[dict] = []
    best = 0.0
    accepted: Path | None = None

    logger.info("grading the starting checkpoint")
    started = time.perf_counter()
    baseline = grade(session, blind, **_grade_kwargs(config))
    best = baseline.combined_accuracy
    row = _row(
        generation=0,
        decision="baseline",
        score=baseline,
        proposed_math=0,
        proposed_code=0,
        verified=0,
        fresh=0,
        samples_drawn=0,
        trained=0,
        train_steps=0,
        train_loss=None,
        checkpoint=None,
        accepted=None,
        seconds=time.perf_counter() - started,
        out_dir=out_dir,
    )
    rows.append(row)
    _write_json(out_dir / "baseline" / "eval.json", baseline.to_dict())
    _persist(rows, seen, out_dir)
    _log_row(row)
    accepted_row = row

    for generation in range(1, config.generations + 1):
        gen_dir = out_dir / "generations" / f"gen_{generation:03d}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        try:
            row = _generation(
                config,
                session,
                blind,
                seen,
                generation,
                gen_dir,
                best,
                accepted,
                started,
                out_dir,
                accepted_row,
            )
        except Exception as exc:
            logger.error("generation %s crashed: %s", generation, exc)
            logger.error(traceback.format_exc())
            session.rollback()
            row = _failure_row(
                generation,
                "error",
                accepted_row,
                str(exc),
                time.perf_counter() - started,
                accepted,
                out_dir,
            )
        else:
            if row["decision"] == "keep":
                best = float(row["combined_accuracy"])
                accepted = gen_dir / "checkpoint"
                accepted_row = row
        rows.append(row)
        _persist(rows, seen, out_dir)
        _log_row(row)

    rows[:] = _patch_skips(rows)
    _write_json(out_dir / "metrics.json", rows)
    _write_csv(out_dir / "metrics.csv", rows)
    write_experiment_log(out_dir)
    render_charts(out_dir)
    logger.info("wrote charts under %s", out_dir)
    return rows


def _generation(
    config: RunConfig,
    session,
    blind: BlindSet,
    seen: SeenStore,
    generation: int,
    gen_dir: Path,
    best: float,
    accepted: Path | None,
    started: float,
    out_dir: Path,
    previous: dict,
) -> dict:
    raw: list[dict] = []
    math_tasks = _propose_math(config, session, seen, generation, raw)
    code_tasks = _propose_code(config, session, seen, generation, raw)
    math_examples, math_drawn = _solve_math(config, session, seen, generation, math_tasks, raw)
    code_examples, code_drawn = _solve_code(config, session, seen, generation, code_tasks, raw)
    examples: list[Example] = [*math_examples, *code_examples]
    samples_drawn = math_drawn + code_drawn
    _write_jsonl(gen_dir / "raw.jsonl", raw)
    _write_jsonl(gen_dir / "verified.jsonl", [item.to_dict() for item in examples])

    fresh = seen.filter_new(examples)
    _write_jsonl(gen_dir / "train.jsonl", [item.to_dict() for item in fresh])
    logger.info(
        "generation %s proposed math=%s code=%s verified=%s fresh=%s",
        generation,
        len(math_tasks),
        len(code_tasks),
        len(examples),
        len(fresh),
    )
    if not fresh:
        # Weights did not change, so the held-out score stays where it was.
        return _unchanged_row(
            generation,
            "skip",
            previous,
            len(math_tasks),
            len(code_tasks),
            len(examples),
            accepted,
            time.perf_counter() - started,
            out_dir,
            samples_drawn=samples_drawn,
        )

    checkpoint = gen_dir / "checkpoint"
    try:
        summary = session.finetune(fresh, checkpoint)
    except Exception as exc:
        logger.error("training failed: %s", exc)
        session.rollback()
        return _unchanged_row(
            generation,
            "train_failed",
            previous,
            len(math_tasks),
            len(code_tasks),
            len(examples),
            accepted,
            time.perf_counter() - started,
            out_dir,
            fresh=len(fresh),
            samples_drawn=samples_drawn,
            error=str(exc),
        )

    _write_json(checkpoint / "train_meta.json", summary)
    try:
        score = grade(session, blind, **_grade_kwargs(config, generation=generation))
    except Exception as exc:
        logger.error("evaluation failed: %s", exc)
        session.rollback()
        return _unchanged_row(
            generation,
            "eval_failed",
            previous,
            len(math_tasks),
            len(code_tasks),
            len(examples),
            accepted,
            time.perf_counter() - started,
            out_dir,
            fresh=len(fresh),
            samples_drawn=samples_drawn,
            trained=len(fresh),
            train_steps=int(summary["steps"]),
            train_loss=float(summary["mean_loss"]),
            checkpoint=checkpoint,
            error=str(exc),
        )

    _write_json(gen_dir / "eval.json", score.to_dict())
    improved = score.combined_accuracy > best + config.min_delta
    if improved:
        session.commit(checkpoint)
        decision = "keep"
        accepted_path = checkpoint
    else:
        session.rollback()
        decision = "rollback"
        accepted_path = accepted
    return _row(
        generation=generation,
        decision=decision,
        score=score,
        proposed_math=len(math_tasks),
        proposed_code=len(code_tasks),
        verified=len(examples),
        fresh=len(fresh),
        samples_drawn=samples_drawn,
        trained=len(fresh),
        train_steps=int(summary["steps"]),
        train_loss=float(summary["mean_loss"]),
        checkpoint=checkpoint,
        accepted=accepted_path,
        seconds=time.perf_counter() - started,
        out_dir=out_dir,
    )


def _propose_math(config, session, seen: SeenStore, generation: int, raw: list[dict]) -> list[str]:
    found: list[str] = []
    attempts = 0
    limit = max(1, config.math_problems_per_gen * config.propose_attempts_factor)
    while len(found) < config.math_problems_per_gen and attempts < limit:
        attempts += 1
        prompt = propose_math()
        completion = session.generate(
            prompt,
            n=1,
            temperature=config.temperature,
            max_new_tokens=config.max_new_tokens,
            seed=_seed(config.seed, generation, attempts, 0),
            kind="propose_math",
        )[0]
        raw.append({"kind": "propose_math", "prompt": prompt, "completion": completion[:2000]})
        question = parse_math_problem(completion)
        if question is None or question in found or seen.blocked_problem(question):
            continue
        seen.remember(question)
        found.append(question)
        logger.info("math proposal: %s", question)
    return found


def _propose_code(config, session, seen: SeenStore, generation: int, raw: list[dict]) -> list[CodeTask]:
    found: list[CodeTask] = []
    attempts = 0
    limit = max(1, config.code_problems_per_gen * config.propose_attempts_factor)
    while len(found) < config.code_problems_per_gen and attempts < limit:
        attempts += 1
        prompt = propose_code()
        completion = session.generate(
            prompt,
            n=1,
            temperature=config.temperature,
            max_new_tokens=config.max_new_tokens,
            seed=_seed(config.seed, generation, 100 + attempts, 0),
            kind="propose_code",
        )[0]
        raw.append({"kind": "propose_code", "prompt": prompt, "completion": completion[:2000]})
        parsed = parse_code_proposal(completion)
        if parsed is None:
            continue
        task = CodeTask(*parsed)
        if any(existing.name == task.name for existing in found):
            continue
        if seen.blocked_problem(task.problem):
            continue
        seen.remember(task.problem)
        found.append(task)
        logger.info("code proposal: %s", task.problem)
    return found


def _solve_math(config, session, seen, generation, problems: list[str], raw: list[dict]) -> tuple[list[Example], int]:
    del seen
    examples: list[Example] = []
    drawn = 0
    for index, problem in enumerate(problems):
        prompt = solve_math(problem)
        samples = session.generate(
            prompt,
            n=config.samples_per_problem,
            temperature=config.temperature,
            max_new_tokens=config.max_new_tokens,
            seed=_seed(config.seed, generation, 200 + index, 0),
            kind="solve_math",
        )
        drawn += len(samples)
        raw.append({"kind": "solve_math", "problem": problem, "completions": [item[:2000] for item in samples]})
        answer = majority_answer(samples, config.min_votes)
        logger.info("math consensus for %r -> %s", problem, answer)
        if answer is None:
            continue
        for completion in agreeing_completions(samples, answer, config.max_solutions_kept):
            examples.append(
                Example(
                    domain="math",
                    problem=problem,
                    prompt=prompt,
                    completion=completion,
                    consensus=answer,
                )
            )
    return examples, drawn


def _solve_code(config, session, seen, generation, tasks: list[CodeTask], raw: list[dict]) -> tuple[list[Example], int]:
    del seen
    examples: list[Example] = []
    drawn = 0
    for index, task in enumerate(tasks):
        test_prompt = write_tests(task.name, task.signature, task.spec)
        test_raw = session.generate(
            test_prompt,
            n=1,
            temperature=config.temperature,
            max_new_tokens=config.max_new_tokens,
            seed=_seed(config.seed, generation, 300 + index, 0),
            kind="write_tests",
        )[0]
        impl_prompt = implement(task.name, task.signature, task.spec)
        solutions = session.generate(
            impl_prompt,
            n=config.samples_per_problem,
            temperature=config.temperature,
            max_new_tokens=config.max_new_tokens,
            seed=_seed(config.seed, generation, 400 + index, 0),
            kind="implement",
        )
        drawn += len(solutions)
        raw.append(
            {
                "kind": "solve_code",
                "problem": task.problem,
                "tests": test_raw[:2000],
                "completions": [item[:2000] for item in solutions],
            }
        )
        asserts, passing = select_solutions(
            task.name,
            task.signature,
            test_raw,
            solutions,
            timeout_s=config.sandbox_timeout_s,
            memory_mb=config.sandbox_memory_mb,
            limit=config.max_solutions_kept,
        )
        for source in passing:
            examples.append(
                Example(
                    domain="code",
                    problem=task.problem,
                    prompt=impl_prompt,
                    completion=source,
                    consensus="passed:" + "|".join(asserts),
                )
            )
        logger.info("code %s kept %s solution(s) across %s asserts", task.name, len(passing), len(asserts))
    return examples, drawn


def _grade_kwargs(config: RunConfig, generation: int = 0) -> dict:
    tokens = config.eval_max_new_tokens or config.max_new_tokens
    return {
        "max_new_tokens": tokens,
        "seed": config.seed + 10_000 * generation,
        "sandbox_timeout_s": config.sandbox_timeout_s,
        "sandbox_memory_mb": config.sandbox_memory_mb,
    }


def _seed(base: int, generation: int, index: int, sample: int) -> int:
    return base + generation * 100_003 + index * 97 + sample


def _rel(path: Path | None, root: Path) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _row(
    *,
    generation: int,
    decision: str,
    score: Score,
    proposed_math: int,
    proposed_code: int,
    verified: int,
    fresh: int,
    samples_drawn: int,
    trained: int,
    train_steps: int,
    train_loss: float | None,
    checkpoint: Path | None,
    accepted: Path | None,
    seconds: float,
    out_dir: Path,
) -> dict:
    return {
        "generation": generation,
        "decision": decision,
        "math_correct": score.math_correct,
        "math_total": score.math_total,
        "math_accuracy": score.math_accuracy,
        "code_correct": score.code_correct,
        "code_total": score.code_total,
        "code_accuracy": score.code_accuracy,
        "combined_accuracy": score.combined_accuracy,
        "proposed_math": proposed_math,
        "proposed_code": proposed_code,
        "verified": verified,
        "fresh": fresh,
        "samples_drawn": samples_drawn,
        "rejected": max(0, samples_drawn - fresh),
        "trained": trained,
        "train_steps": train_steps,
        "train_loss": train_loss,
        "checkpoint": _rel(checkpoint, out_dir),
        "accepted_checkpoint": _rel(accepted, out_dir),
        "seconds": round(seconds, 3),
    }


def _unchanged_row(
    generation: int,
    decision: str,
    previous: dict,
    proposed_math: int,
    proposed_code: int,
    verified: int,
    accepted: Path | None,
    seconds: float,
    out_dir: Path,
    fresh: int = 0,
    samples_drawn: int = 0,
    trained: int = 0,
    train_steps: int = 0,
    train_loss: float | None = None,
    checkpoint: Path | None = None,
    error: str | None = None,
) -> dict:
    """Score stays at the last graded row because the weights were restored."""
    row = {
        "generation": generation,
        "decision": decision,
        "math_correct": previous["math_correct"],
        "math_total": previous["math_total"],
        "math_accuracy": previous["math_accuracy"],
        "code_correct": previous["code_correct"],
        "code_total": previous["code_total"],
        "code_accuracy": previous["code_accuracy"],
        "combined_accuracy": previous["combined_accuracy"],
        "proposed_math": proposed_math,
        "proposed_code": proposed_code,
        "verified": verified,
        "fresh": fresh,
        "samples_drawn": samples_drawn,
        "rejected": max(0, samples_drawn - fresh),
        "trained": trained,
        "train_steps": train_steps,
        "train_loss": train_loss,
        "checkpoint": _rel(checkpoint, out_dir),
        "accepted_checkpoint": _rel(accepted, out_dir),
        "seconds": round(seconds, 3),
    }
    if error:
        row["error"] = error
    return row


def _failure_row(generation, decision, previous, error, seconds, accepted, out_dir) -> dict:
    row = dict(previous)
    row["generation"] = generation
    row["decision"] = decision
    row["seconds"] = round(seconds, 3)
    row["error"] = error
    row["train_steps"] = 0
    row["train_loss"] = None
    row["checkpoint"] = None
    row["proposed_math"] = 0
    row["proposed_code"] = 0
    row["verified"] = 0
    row["fresh"] = 0
    row["samples_drawn"] = 0
    row["rejected"] = 0
    row["trained"] = 0
    row["accepted_checkpoint"] = _rel(accepted, out_dir)
    return row


def _persist(rows: list[dict], seen: SeenStore, out_dir: Path) -> None:
    # Copy domain counts onto skip rows from the previous graded row so the
    # chart does not drop to zero when a generation does not change weights.
    patched = _patch_skips(rows)
    (out_dir / "metrics.json").write_text(json.dumps(patched, indent=2) + "\n", encoding="utf-8")
    _write_csv(out_dir / "metrics.csv", patched)
    seen.save(out_dir / "seen.json")
    with (out_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": time.time(), "row": patched[-1]}) + "\n")


def _patch_skips(rows: list[dict]) -> list[dict]:
    """Keep skip/failure rows on the last accepted score.

    A rollback row stores the rejected candidate's score, so it must not
    become the score later unchanged generations copy.
    """
    patched: list[dict] = []
    last_accepted: dict | None = None
    score_keys = (
        "math_correct",
        "math_total",
        "math_accuracy",
        "code_correct",
        "code_total",
        "code_accuracy",
        "combined_accuracy",
    )
    copy_from_accepted = {"skip", "train_failed", "eval_failed", "error"}
    for row in rows:
        current = dict(row)
        if current["decision"] in copy_from_accepted and last_accepted is not None:
            for key in score_keys:
                current[key] = last_accepted[key]
        patched.append(current)
        if current["decision"] in {"baseline", "keep"}:
            last_accepted = current
    return patched


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: "" if row.get(key) is None else row.get(key, "") for key in CSV_FIELDS}
            )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _log_row(row: dict) -> None:
    logger.info(
        "gen %s %s combined=%.3f math=%.3f code=%.3f fresh=%s steps=%s",
        row["generation"],
        row["decision"],
        float(row["combined_accuracy"]),
        float(row["math_accuracy"]),
        float(row["code_accuracy"]),
        row["fresh"],
        row["train_steps"],
    )
