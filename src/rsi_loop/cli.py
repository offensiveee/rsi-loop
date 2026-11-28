"""Command line interface for the self-improvement loop."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rsi_loop import __version__
from rsi_loop.config import RunConfig, load_config, resolve_device
from rsi_loop.dryrun import DrySession
from rsi_loop.evaluate import grade, load_blind_set
from rsi_loop.loop import run_loop
from rsi_loop.plotting import plot_metrics
from rsi_loop.session import HFSession


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "plot":
        return _cmd_plot(args)
    parser.print_help()
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rsi-loop",
        description="Local recursive self-improvement loop for a causal language model.",
    )
    parser.add_argument("--version", action="version", version=f"rsi-loop {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="propose, verify, fine-tune, and keep or roll back")
    run.add_argument("--config", type=Path, help="YAML config file")
    run.add_argument("--model", help="Hugging Face model id or local path")
    run.add_argument("--generations", type=int)
    run.add_argument("--output", help="directory for metrics, logs, and checkpoints")
    run.add_argument("--device", choices=["auto", "cpu", "cuda"])
    run.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"])
    run.add_argument("--backend", choices=["hf", "vllm", "dry-run"])
    run.add_argument("--blind-set", help="builtin, gsm8k:N, or a JSON file")
    run.add_argument("--samples", type=int, help="solutions drawn per problem")
    run.add_argument("--math-problems", type=int)
    run.add_argument("--code-problems", type=int)
    run.add_argument("--train-steps", type=int)
    run.add_argument("--max-new-tokens", type=int)
    run.add_argument("--temperature", type=float)
    run.add_argument("--seed", type=int)
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise the loop with a scripted stand-in instead of a model",
    )
    run.add_argument("--trust-remote-code", action="store_true")

    evaluate = sub.add_parser("eval", help="grade a model on a blind set")
    evaluate.add_argument("--model", required=True, help="Hugging Face model id or local path")
    evaluate.add_argument("--blind-set", default="builtin")
    evaluate.add_argument("--output", default="results/eval.json")
    evaluate.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    evaluate.add_argument("--dtype", default="auto")
    evaluate.add_argument("--max-new-tokens", type=int, default=128)
    evaluate.add_argument("--adapter", help="optional LoRA directory to load")
    evaluate.add_argument("--trust-remote-code", action="store_true")

    plot = sub.add_parser("plot", help="draw held-out accuracy from metrics.json")
    plot.add_argument("--metrics", required=True, type=Path)
    plot.add_argument("--output", type=Path)
    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    overrides = {
        "model_id": args.model,
        "generations": args.generations,
        "output_dir": args.output,
        "device": args.device,
        "dtype": args.dtype,
        "backend": args.backend,
        "blind_set": getattr(args, "blind_set", None),
        "samples_per_problem": args.samples,
        "math_problems_per_gen": args.math_problems,
        "code_problems_per_gen": args.code_problems,
        "train_max_steps": args.train_steps,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
    }
    if args.dry_run:
        overrides["dry_run"] = True
        overrides["backend"] = "dry-run"
    if args.trust_remote_code:
        overrides["trust_remote_code"] = True
    config = load_config(args.config, overrides)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_logging(out_dir / "run.log")
    logging.info("rsi-loop %s", __version__)
    blind = load_blind_set(config.blind_set)
    session = build_session(config, blind)
    rows = run_loop(config, session, blind, out_dir)
    _print_table(rows)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    config = RunConfig(
        model_id=args.model,
        device=device,
        dtype=args.dtype,
        backend="hf",
        max_new_tokens=args.max_new_tokens,
        trust_remote_code=args.trust_remote_code,
        output_dir=str(Path(args.output).parent),
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _configure_logging(out_path.parent / "eval.log")
    blind = load_blind_set(args.blind_set)
    session = HFSession(config, device)
    if args.adapter:
        session.accepted_dir = Path(args.adapter)
    score = grade(
        session,
        blind,
        max_new_tokens=args.max_new_tokens,
        seed=config.seed,
        sandbox_timeout_s=config.sandbox_timeout_s,
        sandbox_memory_mb=config.sandbox_memory_mb,
    )
    out_path.write_text(json.dumps(score.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(
        f"math {score.math_correct}/{score.math_total}  "
        f"code {score.code_correct}/{score.code_total}  "
        f"combined {score.combined_accuracy:.3f}"
    )
    print(f"wrote {out_path}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise SystemExit("metrics file must be a non-empty list")
    destination = args.output or args.metrics.with_suffix(".png")
    plot_metrics(rows, destination)
    print(f"wrote {destination}")
    return 0


def build_session(config: RunConfig, blind):
    if config.dry_run or config.backend == "dry-run":
        logging.info("using the scripted dry-run session")
        return DrySession(blind)
    device = resolve_device(config.device)
    if config.backend == "vllm" and device != "cuda":
        raise SystemExit("the vLLM backend needs a CUDA device; use --backend hf on CPU")
    logging.info("using the Hugging Face session on %s", device)
    return HFSession(config, device)


def _configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )


def _print_table(rows: list[dict]) -> None:
    print(
        f"{'gen':>4}  {'decision':<14}  {'math':>8}  {'code':>8}  {'combined':>8}  {'fresh':>5}  {'steps':>5}"
    )
    for row in rows:
        print(
            f"{row['generation']:>4}  {row['decision']:<14}  "
            f"{row['math_accuracy']:>8.3f}  {row['code_accuracy']:>8.3f}  "
            f"{row['combined_accuracy']:>8.3f}  {row['fresh']:>5}  {row['train_steps']:>5}"
        )
