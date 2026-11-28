import json
from pathlib import Path

from rsi_loop.cli import main
from rsi_loop.config import RunConfig
from rsi_loop.dryrun import DrySession
from rsi_loop.evaluate import load_blind_set
from rsi_loop.loop import run_loop


def test_dry_run_keeps_then_rolls_back(tmp_path: Path):
    blind = load_blind_set("builtin")
    config = RunConfig(
        generations=2,
        math_problems_per_gen=2,
        code_problems_per_gen=1,
        samples_per_problem=3,
        min_votes=2,
        dry_run=True,
        backend="dry-run",
        output_dir=str(tmp_path),
    )
    rows = run_loop(config, DrySession(blind), blind, tmp_path)
    decisions = [row["decision"] for row in rows]
    assert decisions == ["baseline", "keep", "rollback"]
    assert rows[0]["combined_accuracy"] == 0.0
    assert rows[1]["math_accuracy"] == 1.0
    assert rows[1]["code_accuracy"] == 0.0
    assert rows[1]["combined_accuracy"] == 0.5
    assert rows[1]["fresh"] == 3
    assert rows[1]["train_steps"] == 3
    assert rows[2]["math_accuracy"] == 0.0
    assert rows[2]["combined_accuracy"] == 0.0
    assert rows[2]["accepted_checkpoint"] == "generations/gen_001/checkpoint"

    train = [
        json.loads(line)
        for line in (tmp_path / "generations" / "gen_001" / "train.jsonl").read_text().splitlines()
    ]
    problems = {item["problem"] for item in train}
    for question in (item.question for item in blind.math):
        assert question not in problems
    assert (tmp_path / "plot.png").stat().st_size > 1000
    assert (tmp_path / "metrics.csv").read_text().startswith("generation,")


def test_second_generation_does_not_reuse_problems(tmp_path: Path):
    blind = load_blind_set("builtin")
    config = RunConfig(generations=2, dry_run=True, backend="dry-run")
    run_loop(config, DrySession(blind), blind, tmp_path)
    first = _problems(tmp_path / "generations" / "gen_001" / "train.jsonl")
    second = _problems(tmp_path / "generations" / "gen_002" / "train.jsonl")
    assert first.isdisjoint(second)
    assert first and second


def test_cli_dry_run(tmp_path: Path):
    code = main(["run", "--dry-run", "--generations", "2", "--output", str(tmp_path)])
    assert code == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert [row["decision"] for row in metrics] == ["baseline", "keep", "rollback"]


def _problems(path: Path) -> set[str]:
    return {json.loads(line)["problem"] for line in path.read_text().splitlines()}
