import json
from pathlib import Path

import pytest

from rsi_loop.cli import build_session, main
from rsi_loop.config import RunConfig, load_config
from rsi_loop.evaluate import load_blind_set
from rsi_loop.plotting import plot_metrics


def test_yaml_and_cli_overrides(tmp_path: Path):
    path = tmp_path / "run.yaml"
    path.write_text("generations: 3\nmodel_id: local-model\nseed: 4\n", encoding="utf-8")
    config = load_config(path, {"generations": 5, "seed": None})
    assert config.generations == 5
    assert config.model_id == "local-model"
    assert config.seed == 4


def test_unknown_config_key_is_rejected(tmp_path: Path):
    path = tmp_path / "run.yaml"
    path.write_text("not_a_real_option: 1\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        load_config(path, {})


def test_plot_writes_a_png(tmp_path: Path):
    rows = [
        {
            "generation": 0,
            "decision": "baseline",
            "math_accuracy": 0.0,
            "code_accuracy": 0.0,
            "combined_accuracy": 0.0,
        },
        {
            "generation": 1,
            "decision": "keep",
            "math_accuracy": 0.5,
            "code_accuracy": 0.0,
            "combined_accuracy": 0.25,
        },
    ]
    destination = tmp_path / "plot.png"
    plot_metrics(rows, destination)
    assert destination.stat().st_size > 1000


def test_vllm_backend_is_rejected_on_cpu():
    config = RunConfig(backend="vllm", device="cpu")
    with pytest.raises(SystemExit, match="CUDA"):
        build_session(config, load_blind_set("builtin"))


def test_plot_command(tmp_path: Path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps(
            [
                {
                    "generation": 0,
                    "decision": "baseline",
                    "math_accuracy": 0.25,
                    "code_accuracy": 0.0,
                    "combined_accuracy": 0.125,
                }
            ]
        ),
        encoding="utf-8",
    )
    destination = tmp_path / "out.png"
    assert main(["plot", "--metrics", str(metrics), "--output", str(destination)]) == 0
    assert destination.stat().st_size > 1000
