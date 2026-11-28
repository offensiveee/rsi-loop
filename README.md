<img src="docs/assets/hero.svg" alt="rsi-loop: propose, verify, tune, and gate a small language model" width="100%">

[![tests](https://img.shields.io/github/actions/workflow/status/offensiveee/rsi-loop/ci.yml?style=flat-square&label=tests)](https://github.com/offensiveee/rsi-loop/actions)
[![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![pytest](https://img.shields.io/badge/tests-pytest-0A7?style=flat-square)](https://github.com/offensiveee/rsi-loop/actions)

**A local loop that lets a small causal language model write its own practice problems, check them without a teacher, and keep a LoRA checkpoint only when a held-out score goes up.**

Author: [Assaf Alassaf](https://github.com/offensiveee)

## Contents

- [What this is](#what-this-is)
- [How the loop works](#how-the-loop-works)
- [Measured results](#measured-results)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Safety](#safety)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [License](#license)

## What this is

`rsi-loop` runs generations of self-training on any Hugging Face causal LM. The same model proposes arithmetic questions and tiny Python functions, samples several solutions, and keeps a solution only when a check that does not use an answer key succeeds. Surviving rows train a LoRA adapter. The new adapter replaces the accepted checkpoint only when held-out accuracy rises. A tie or a drop reloads the previous weights.

This repository is an independent implementation. It was inspired by Eric ([@Ex0byt](https://x.com/Ex0byt) / [eelbaz](https://github.com/eelbaz)) and the loop announced with Inkling-2-Mini. That project has no license, so none of its code, paper, or prose is used here. The system in this repo is a general LoRA loop for ordinary causal models. It does not reproduce that 26B mixture-of-experts edit, and it does not claim those reported scores.

## How the loop works

1. The model proposes problems. Math is a question. Code is a name, a one-sentence spec, and a signature, with no body and no tests.
2. It samples several solutions. Code tests are sampled from the spec in a separate call, so the implementation prompt never sees them.
3. A solution is kept only when a teacher-free check passes.
   - Math: one number is shared by at least `min_votes` samples and beats every other number. `4`, `+4`, and `4.0` count as the same answer.
   - Code: at least two plain `assert` lines, a stub that returns `None` must fail them, and the extracted function must pass them in the sandbox.
4. Duplicate solutions, problems already used, and anything that matches the held-out set are dropped.
5. The remaining pairs train a LoRA adapter. Base weights stay frozen.
6. The candidate is graded on a blind set. Math is exact match. Code is hidden tests. The gate uses the unweighted mean of the two accuracies.
7. The candidate is kept only on a strict improvement. Otherwise the run rolls back.

Generation 0 is the untouched model. Later rows are the candidate that was just trained, including candidates that were then discarded. `accepted_checkpoint` is what the next generation actually starts from.

```mermaid
flowchart TD
    A[Start from the base model] --> B[Grade the blind set]
    B --> C[Propose math questions and code specs]
    C --> D[Sample several solutions]
    D --> E{Self-check}
    E -->|math| F[Unique majority number]
    E -->|code| G[Sandbox: tests pass and the stub fails]
    F --> H[Drop dupes, repeats, and blind items]
    G --> H
    H --> I{Any new verified samples?}
    I -->|no| J[Skip the update]
    I -->|yes| K[LoRA-tune a candidate]
    K --> L[Grade the blind set again]
    L --> M{Combined accuracy improved?}
    M -->|yes| N[Keep the adapter]
    M -->|no| O[Roll back to the last accepted adapter]
    J --> P[Next generation]
    N --> P
    O --> P
    P --> C
```

## Measured results

These numbers were measured on this repository's build machine: 4 CPU cores, no GPU, 28 Nov 2026. The command was:

```bash
rsi-loop run --config configs/hard_cpu.yaml
```

Model: `Qwen/Qwen2.5-0.5B-Instruct`, float32. Blind set: GSM8K test, first 8 questions, and HumanEval test, first 4 tasks (`mix:gsm8k=8,humaneval=4`). Both splits were loaded from Hugging Face. The offline fallback was not used. The run log covers 127 seconds, from the first log line to the charts. Full logs and per-item predictions are in [`results/hard_cpu/`](results/hard_cpu).

| Generation | Decision | GSM8K | HumanEval | Combined | Samples kept | Samples rejected | LoRA steps | Mean loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | baseline | 0/8 | 3/4 | 0.375 | 0 | 0 | 0 | — |
| 1 | rollback | 0/8 | 3/4 | 0.375 | 2 | 7 | 8 | 0.00872 |
| 2 | rollback | 0/8 | 3/4 | 0.375 | 2 | 7 | 8 | 0.00730 |

Combined accuracy is the unweighted mean of the two domain accuracies, so 0/8 and 3/4 is 0.375. The score did not rise, and both adapters were rolled back. That is the gate working. It is not an accuracy gain.

The base model passed HumanEval tasks 0 (`has_close_elements`), 2 (`truncate_number`), and 3 (`below_zero`). It failed task 1 (`separate_paren_groups`). Every GSM8K item was wrong. Several replies were still reasoning when the 128-token cap cut them off. One finished answer was explicit and wrong (`FINAL: 1800` on the sprint problem, whose gold answer is 540).

The self-checks that did pass were easy arithmetic the model already agreed on, with no answer key:

- Generation 1: "What is 10 - 2?" agreed on 8. "What is 2 + 3?" agreed on 5.
- Generation 2: "What is 12 plus 15?" agreed on 27. "What is 5 + 7?" agreed on 12.

Both code proposals were `hello_world` with a single assert. The verifier requires two asserts, so those samples were rejected and no code row was trained. Each generation drew 9 solution samples, kept 2, and rejected 7.

The adapter did change before each rollback (270,336 trainable parameters):

- Generation 1: checksum 2869.71 to 2978.59. Step loss 0.0358 to 0.00066.
- Generation 2 reloaded the base model and attached a fresh adapter: checksum 2877.29 to 2982.99. Step loss 0.0294 to 0.00058.

![Held-out accuracy by generation](docs/assets/accuracy.png)

![Samples kept and rejected](docs/assets/samples.png)

![LoRA training loss](docs/assets/loss.png)

An earlier run on the packaged 4-question, 2-function toy set is in [`results/cpu_demo/`](results/cpu_demo). That base model scored 4/4 math and 2/2 code (combined 1.000) in 35.3 seconds, so the gate also rolled both generations back. The harder split above is the one with room to move, and on this run it did not move.

vLLM was not used. Nothing in this table was measured on a GPU.

## Quickstart

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

On a machine with an NVIDIA driver, install a CUDA build of PyTorch instead of the CPU wheel, then install the package the same way.

### CPU demo

Scripted loop, no download. The stand-in is told to answer the built-in math items only at one stage, so generation 1 is kept and generation 2 is rolled back. Those scores are not model measurements.

```bash
rsi-loop run --dry-run --generations 2 --output results/dry_run
```

The measured CPU run, with a real model and the GSM8K plus HumanEval slice:

```bash
pip install 'rsi-loop[datasets]'
rsi-loop run --config configs/hard_cpu.yaml
```

`OMP_NUM_THREADS` can be set to the core count. If the Hub cannot be reached, the same spec falls back to the packaged multi-step set in `src/rsi_loop/data/hard_offline.json` and records that in `blind_set.json`.

### Single GPU

```bash
rsi-loop run --config configs/single_gpu.yaml
```

`device: auto` and `dtype: auto` select CUDA and bfloat16 when the GPU supports it. This config uses the same 0.5B model and the same 8+4 blind slice, with more proposals and generations. An 8 GB GPU is enough for this model. Around 1B–3B is more comfortable at 16 GB. Swap `model_id` for another causal LM if it fits. There is no 4-bit path, and the process uses one device.

### vLLM

vLLM is an optional sampler for the proposal and solution calls. Grading and the LoRA step still use Hugging Face, and vLLM is unloaded before training so the two do not share the GPU. It requires CUDA. It was not run on the machine that produced the charts above.

```bash
pip install 'rsi-loop[vllm]'
rsi-loop run --config configs/single_gpu.yaml --backend vllm
```

Grade a checkpoint, or redraw the accuracy chart:

```bash
rsi-loop eval --model Qwen/Qwen2.5-0.5B-Instruct --blind-set mix:gsm8k=8,humaneval=4 --output results/eval.json
rsi-loop plot --metrics results/hard_cpu/metrics.json --output results/hard_cpu/plot.png
```

### What a run writes

```text
results/<run>/
  metrics.json          one row per generation, including the baseline
  metrics.csv
  accuracy.png          held-out math, code, and combined accuracy
  samples.png           kept and rejected solution samples
  loss.png              per-step LoRA loss
  plot.png              same accuracy chart, kept for the plot command
  blind_set.json        which split was graded, and whether the offline fallback was used
  events.jsonl
  run.log
  baseline/eval.json
  generations/gen_001/  raw samples, verified rows, train rows, eval, adapter
```

`decision` is `baseline`, `keep`, `rollback`, `skip`, `train_failed`, `eval_failed`, or `error`.

## Configuration

YAML keys match the CLI. A flag overrides the file when you pass it.

| Key | Default | Role |
| --- | --- | --- |
| `model_id` | `Qwen/Qwen2.5-0.5B-Instruct` | Hugging Face id or a local directory |
| `generations` | `2` | Propose-verify-train cycles after the baseline |
| `math_problems_per_gen` | `2` | New arithmetic questions to ask for |
| `code_problems_per_gen` | `1` | New function specs to ask for |
| `samples_per_problem` | `3` | Solutions drawn for each problem |
| `min_votes` | `2` | Smallest unique majority that keeps a math answer |
| `max_new_tokens` | `128` | Cap on each completion, including held-out grading |
| `temperature` | `0.7` | `0` makes every sample identical, so a parsed number always "agrees" |
| `device` | `auto` | `cpu` or `cuda` |
| `dtype` | `auto` | `float32` on CPU, `bfloat16` or `float16` on CUDA |
| `backend` | `hf` | `hf`, `vllm`, or `dry-run` |
| `lora_r`, `lora_alpha` | `8`, `16` | LoRA rank and scale. Targets are attention projections |
| `train_max_steps` | `20` | Optimizer steps per generation |
| `train_lr` | `0.0002` | AdamW learning rate on the adapter only |
| `max_seq_length` | `256` | Tokens kept from each training pair |
| `sandbox_timeout_s` | `2` | Wall clock for one generated program |
| `sandbox_memory_mb` | `512` | Address-space cap inside the child |
| `blind_set` | `builtin` | `builtin`, `hard`, `gsm8k:N`, `humaneval:N`, `mbpp:N`, `mix:...`, or a JSON file |
| `min_delta` | `0` | Smallest combined-accuracy rise that counts as an improvement |
| `output_dir` | `results/run` | Metrics, charts, and adapters |

`builtin` is four original one-step questions and two functions. `hard` is eight original multi-step questions and four functions, stored in the package. `gsm8k:N`, `humaneval:N`, and `mbpp:N` read public test splits. `mix:gsm8k=8,humaneval=4` joins them. A failed download uses `hard` and sets `fallback: true` in `blind_set.json`.

A JSON file has this shape:

```json
{
  "math": [{"id": "m1", "question": "What is 6 + 7?", "answer": "13"}],
  "code": [{
    "id": "c1",
    "prompt": "Write a function def twice(n): that doubles its argument.",
    "entry": "twice",
    "tests": ["assert twice(3) == 6", "assert twice(0) == 0"]
  }]
}
```

A code item may set `harness` to a Python snippet run after the function. HumanEval items use the official `check(entry)` harness. The model is shown the prompt only.

## Project structure

```text
src/rsi_loop/
  loop.py            generation cycle and the keep/rollback gate
  evaluate.py        blind sets, GSM8K, HumanEval, MBPP, offline fallback
  verify_math.py     majority vote
  verify_code.py     assert extraction and the vacuous-stub check
  sandbox.py         subprocess runner
  train.py           LoRA update
  session.py         Hugging Face sampling, optional vLLM
  dryrun.py          scripted stand-in for --dry-run
  data/              builtin and hard offline sets
configs/             cpu demo, harder CPU run, single-GPU start
docs/assets/         banner and charts from the measured run
results/hard_cpu/    logs and metrics for the GSM8K + HumanEval run
tests/               pytest, including a tiny random GPT-2 LoRA loop
```

## Safety

Generated programs run in a child interpreter (`python -I -S`) with a wall-clock timeout, `RLIMIT_CPU`, an address-space cap, a file-size cap, and a short file-descriptor cap. The child asks for a new network namespace when the kernel allows it. Imports of `socket`, `subprocess`, `ssl`, `urllib`, and similar modules are rejected, and `os.system` / `exec*` are patched out. The parent environment is not passed through.

Only the function the grader extracted is executed, then the hidden tests. Other top-level statements in the model output are discarded before the child starts. A short allow-list of standard-library imports from the problem header (`typing`, `math`, and a few others) is kept so annotated signatures can run. `os` is not on that list.

This is a subprocess sandbox, not a virtual machine. A hostile snippet can try to escape the import hook. Treat model output as untrusted and run the loop inside a container or another account when the model is not one you trust. Remote code from a model repository stays off unless you pass `--trust-remote-code`.

## Limitations

- Majority vote can agree on a wrong number. Temperature 0 makes the check trivial whenever a number can be parsed, because every sample matches.
- The solver is asked to end with `FINAL:` and an integer. If it does not, the grader uses the last number in the reply.
- The 128-token cap on the measured run cut off several GSM8K solutions before they stated an answer.
- Model-written tests can still be weak. The stub check rejects suites that pass when the function returns `None`, and a single assert is not enough.
- The loss is the causal language-model loss, with prompt tokens masked when the tokenizer keeps the prompt as a token prefix.
- Six to eight LoRA steps on two easy self-agreed answers did not move GSM8K or HumanEval in the run above.
- The built-in toy set is already solved by this 0.5B model (4/4 and 2/2). Use `hard` or a Hub split when you want a score that can still rise.
- vLLM and multi-GPU were not exercised here.

## Roadmap

- Longer held-out generations, so GSM8K answers are not clipped at 128 tokens.
- A code proposer that more often emits two real asserts, so code rows can enter training.
- A measured GPU run with the vLLM sampler.
- Optional 4-bit loading for models that do not fit in bf16.
- A user-supplied MATH or MBPP JSON path is already supported. A larger public slice is a config change, not a new trainer.

## Citation

This repository was inspired by Eric ([@Ex0byt](https://x.com/Ex0byt) / [eelbaz](https://github.com/eelbaz)):

- Project: <https://github.com/eelbaz/Recursive-Self-Improving-Loopers>
- Announcement: <https://x.com/Ex0byt/status/2126127328921034777>

If you use `rsi-loop`, cite this repository and that announcement separately. The measured table above belongs to this codebase's CPU run. It is not a reproduction of the Inkling figures.

## License

[MIT](LICENSE). Copyright 2026 Assaf Alassaf.
