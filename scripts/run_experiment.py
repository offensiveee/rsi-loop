"""Run a multi-generation experiment and rebuild every chart from its logs.

Usage:
    python scripts/run_experiment.py --config configs/experiment_cpu.yaml
    python scripts/run_experiment.py --from-logs results/experiment_cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rsi_loop.cli import build_session  # noqa: E402
from rsi_loop.config import load_config  # noqa: E402
from rsi_loop.evaluate import load_blind_set  # noqa: E402
from rsi_loop.loop import run_loop  # noqa: E402
from rsi_loop.plotting import render_charts, write_experiment_log  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or replot one rsi-loop experiment.")
    parser.add_argument("--config", type=Path, help="YAML run config")
    parser.add_argument("--from-logs", type=Path, help="rebuild charts from an existing run directory")
    parser.add_argument("--output", type=Path, help="override output_dir")
    args = parser.parse_args(argv)
    if args.from_logs:
        run_dir = args.from_logs
        write_experiment_log(run_dir)
        written = render_charts(run_dir)
        for path in written:
            print(path)
        return 0
    if args.config is None:
        parser.error("pass --config or --from-logs")
    overrides = {}
    if args.output is not None:
        overrides["output_dir"] = str(args.output)
    config = load_config(args.config, overrides)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blind = load_blind_set(config.blind_set)
    session = build_session(config, blind)
    run_loop(config, session, blind, out_dir)
    print(out_dir / "experiment.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
