"""Full loop on a local random GPT-2, with scripted proposals and real LoRA."""

from __future__ import annotations

import json
from pathlib import Path

from rsi_loop.config import RunConfig
from rsi_loop.evaluate import load_blind_set
from rsi_loop.filter import Example
from rsi_loop.loop import run_loop
from rsi_loop.session import HFSession
from rsi_loop.train import encode_pair, select_target_modules
from tests.tiny_factory import write_tiny_model

from transformers import AutoModelForCausalLM, AutoTokenizer


def _scripted(prompt: str, kind: str) -> str:
    if kind == "propose_math":
        # Unique each call because the prompt is identical; the caller passes
        # a changing seed via the session wrapper instead.
        return "PROBLEM: What is 21 + 5?"
    if kind == "solve_math":
        return "21 + 5 = 26\nFINAL: 26"
    if kind == "propose_code":
        return (
            "NAME: add_one\n"
            "SPEC: Return the input integer plus one.\n"
            "SIGNATURE: def add_one(n):\n"
        )
    if kind == "write_tests":
        return "assert add_one(1) == 2\nassert add_one(4) == 5\n"
    if kind == "implement":
        return "def add_one(n):\n    return n + 1\n"
    raise AssertionError(kind)


class CountingSession(HFSession):
    """Real weights for training and eval; canned text for data generation."""

    def __init__(self, config: RunConfig, device: str) -> None:
        super().__init__(config, device)
        self.calls = 0

    def generate(self, prompt, *, n, temperature, max_new_tokens, seed, kind):
        if kind.startswith("eval"):
            return super().generate(
                prompt,
                n=n,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                seed=seed,
                kind=kind,
            )
        self.calls += 1
        if kind == "propose_math":
            text = f"PROBLEM: What is {self.calls} + 30?"
        elif kind == "propose_code":
            name = f"add_one_{self.calls}"
            text = (
                f"NAME: {name}\n"
                "SPEC: Return the input integer plus one.\n"
                f"SIGNATURE: def {name}(n):\n"
            )
        else:
            text = _scripted(prompt, kind).replace("add_one", _entry_name(prompt, kind))
        return [text for _ in range(n)]


def _entry_name(prompt: str, kind: str) -> str:
    if kind not in {"write_tests", "implement"}:
        return "add_one"
    import re

    match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prompt)
    assert match is not None
    return match.group(1)


def test_target_modules_cover_gpt2_conv1d(tmp_path: Path):
    model_dir = write_tiny_model(tmp_path / "tiny")
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    targets = select_target_modules(model)
    assert "c_attn" in targets


def test_encode_pair_masks_the_prompt(tmp_path: Path):
    model_dir = write_tiny_model(tmp_path / "tiny")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    encoded = encode_pair(tokenizer, "What is 2 + 2?", "FINAL: 4", max_length=64)
    assert encoded is not None
    assert -100 in encoded["labels"]
    assert any(label != -100 for label in encoded["labels"])
    assert len(encoded["labels"]) == len(encoded["input_ids"])


def test_loop_trains_and_gates_a_tiny_model(tmp_path: Path):
    model_dir = write_tiny_model(tmp_path / "tiny")
    out = tmp_path / "run"
    config = RunConfig(
        model_id=str(model_dir),
        generations=2,
        math_problems_per_gen=1,
        code_problems_per_gen=1,
        samples_per_problem=3,
        min_votes=2,
        max_new_tokens=8,
        temperature=0.0,
        device="cpu",
        dtype="float32",
        backend="hf",
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        train_max_steps=2,
        train_batch_size=1,
        max_seq_length=384,
        output_dir=str(out),
    )
    blind = load_blind_set("builtin")
    session = CountingSession(config, "cpu")
    rows = run_loop(config, session, blind, out)
    trained = [row for row in rows if row["train_steps"] > 0]
    assert len(trained) == 2
    meta = json.loads((out / "generations" / "gen_001" / "checkpoint" / "train_meta.json").read_text())
    assert meta["steps"] == 2
    assert meta["lora_checksum_before"] != meta["lora_checksum_after"]
    assert meta["mean_loss"] == meta["mean_loss"]  # not NaN
    decisions = {row["decision"] for row in rows}
    assert decisions <= {"baseline", "keep", "rollback", "skip"}
    assert (out / "plot.png").exists()
    # The random model should not be treated as an improvement unless it
    # actually scored above the baseline on the blind items.
    if rows[1]["decision"] == "keep":
        assert rows[1]["combined_accuracy"] > rows[0]["combined_accuracy"]


def test_reloaded_adapter_can_train_again(tmp_path: Path):
    model_dir = write_tiny_model(tmp_path / "tiny")
    config = RunConfig(
        model_id=str(model_dir),
        device="cpu",
        dtype="float32",
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        train_max_steps=1,
        max_seq_length=64,
    )
    session = HFSession(config, "cpu")
    example = Example(
        domain="math",
        problem="What is 2 + 2?",
        prompt="Solve.\nProblem: What is 2 + 2?\n",
        completion="FINAL: 4",
        consensus="4",
    )
    first = tmp_path / "first"
    session.finetune([example], first)
    session.commit(first)
    session.rollback()
    second = session.finetune([example], tmp_path / "second")
    assert second["steps"] == 1
    assert second["lora_checksum_before"] != second["lora_checksum_after"]
