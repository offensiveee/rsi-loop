# rsi-loop

A local recursive self-improvement loop for small causal language models.
Each generation the model writes its own arithmetic questions and tiny Python
functions, checks the answers without an outside teacher, and LoRA-tunes on
the solutions that survive. The new adapter is kept only when held-out
accuracy goes up. Otherwise the run rolls back to the last accepted
checkpoint.

This repository is an independent implementation. It was inspired by Eric
([@Ex0byt](https://x.com/Ex0byt) / [eelbaz](https://github.com/eelbaz)) and the
project announced with Inkling-2-Mini:

- repository: <https://github.com/eelbaz/Recursive-Self-Improving-Loopers>
- announcement: <https://x.com/Ex0byt/status/2126127328921034777>

That repository has no license, so none of its code, paper, or prose is used
here. The announcement describes a specialized loop-dynamics edit on one
26B mixture-of-experts model. This package is a different system: ordinary
Hugging Face causal LMs, self-generated math and code, majority vote, a
subprocess sandbox, and LoRA. It does not reproduce that model and it does
not claim those reported scores.

## What "RSI" means here

The training signal is produced by the same model that is being trained.

1. The model proposes problems. Arithmetic questions are plain text. Coding
   tasks are a name, a one-sentence spec, and a signature, with no body and
   no tests.
2. It samples several solutions. For code, the tests are sampled from the
   spec in a separate call, so the implementation prompt never sees them.
3. It keeps a solution only when a check that does not use a labeled answer
   succeeds.
   - Math: a single number must be shared by at least `min_votes` samples and
     must beat every other number. `4`, `+4`, and `4.0` count as the same
     answer.
   - Code: the asserts must be syntactically boring (one assert per line, no
     imports or dunder tricks), a stub that returns `None` must fail them,
     and the extracted function must pass them inside the sandbox.
4. Exact duplicate solutions, problems already used in an earlier generation,
   and anything that matches the held-out set are dropped.
5. The surviving pairs train a LoRA adapter with a frozen base model.
6. The candidate is graded on a blind set it never trained on. Math is
   exact match. Code is hidden tests. The gate uses the unweighted mean of
   the two accuracies.
7. The candidate replaces the accepted checkpoint only on a strict
   improvement. A tie or a drop reloads the previous adapter.

Generation 0 is a baseline grade of the untouched model. Later rows in
`metrics.json` are the candidate that was just trained, including candidates
that were then thrown away. `accepted_checkpoint` records what the next
generation actually starts from.

```mermaid
flowchart TD
    A[Start from the base model] --> B[Grade the blind set]
    B --> C[Propose math questions and code specs]
    C --> D[Sample several solutions]
    D --> E{Self-check}
    E -->|math| F[Unique majority number]
    E -->|code| G[Sandbox: tests pass, stub fails]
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

## Layout

| Path | Role |
| --- | --- |
| `src/rsi_loop/loop.py` | The generation cycle and the keep/rollback gate |
| `src/rsi_loop/verify_math.py` | Majority vote |
| `src/rsi_loop/verify_code.py` | Test extraction and the vacuous-stub check |
| `src/rsi_loop/sandbox.py` | Subprocess runner with time, memory, and import limits |
| `src/rsi_loop/train.py` | LoRA update |
| `src/rsi_loop/session.py` | Hugging Face sampling, optional vLLM sampling |
| `src/rsi_loop/evaluate.py` | Blind grading, JSON sets, optional GSM8K |
| `src/rsi_loop/dryrun.py` | Scripted stand-in used by `--dry-run` |
| `src/rsi_loop/data/blind_set.json` | Four original arithmetic items and two functions |
| `configs/cpu_demo.yaml` | The CPU smoke run recorded under `results/cpu_demo/` |
| `configs/single_gpu.yaml` | A single-GPU starting point |

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU box
pip install -e ".[dev]"
```

On a machine with an NVIDIA driver, install a CUDA build of PyTorch instead
of the CPU wheel, then install the package the same way. vLLM is optional
and is only useful on a GPU:

```bash
pip install -e ".[dev,vllm]"
```

Loading GSM8K through the datasets library is also optional:

```bash
pip install -e ".[datasets]"
```

## Quickstart

Scripted loop, no download, no GPU. This checks the plumbing. The scores
come from a stand-in that is told to answer the blind math items only at
level 1, so generation 1 is kept and generation 2 is rolled back. They are
not model measurements.

```bash
rsi-loop run --dry-run --generations 2 --output results/dry_run
```

CPU smoke run with Qwen2.5-0.5B-Instruct. Sampling, verification, LoRA,
grading, and the gate all use the model. On a 4-core CPU this is a few
minutes; the run recorded in `results/cpu_demo/` is described below.

```bash
rsi-loop run --config configs/cpu_demo.yaml
```

Single GPU:

```bash
rsi-loop run --config configs/single_gpu.yaml
```

Grade a checkpoint without training, or redraw the chart:

```bash
rsi-loop eval --model Qwen/Qwen2.5-0.5B-Instruct --blind-set builtin --output results/eval.json
rsi-loop plot --metrics results/cpu_demo/metrics.json --output results/cpu_demo/plot.png
```

Useful overrides: `--model`, `--generations`, `--device cpu|cuda`,
`--dtype float32|float16|bfloat16`, `--backend hf|vllm`, `--samples`,
`--train-steps`, `--temperature`, `--blind-set`.

### Blind sets

`builtin` is the small original set shipped in the package. A JSON file with
the same shape can be passed as `--blind-set path.json`:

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

`gsm8k:50` loads the first 50 questions of the GSM8K test split. That needs
`pip install 'rsi-loop[datasets]'` and a network connection. Those questions
are used only for grading. They are also added to the block list so a
generated problem that copies one of them is not trained on. This package
does not ship a MATH or LiveCodeBench dump; point `--blind-set` at your own
JSON export if you want a larger code or contest set.

### What a run writes

```text
results/<run>/
  metrics.json          one row per generation, including the baseline
  metrics.csv
  plot.png              math, code, and combined accuracy
  events.jsonl
  run.log
  seen.json             problems already proposed or trained
  baseline/eval.json    per-item baseline predictions
  generations/gen_001/
    raw.jsonl           proposals and samples
    verified.jsonl
    train.jsonl         rows that survived the filters
    eval.json
    checkpoint/         LoRA adapter, when training ran
```

`decision` is `baseline`, `keep`, `rollback`, `skip` (nothing new verified),
`train_failed`, `eval_failed`, or `error`.

## Hardware

| Setup | What to expect |
| --- | --- |
| Laptop CPU | `--dry-run` finishes in seconds. No model is loaded. |
| 4 CPU cores, about 8 GB free RAM | `configs/cpu_demo.yaml` (Qwen2.5-0.5B-Instruct, two generations) is a pipeline check. A 135M model is faster but often fails to emit a parseable proposal, and the loop then skips the update. |
| One NVIDIA GPU, 8 GB | The same 0.5B config in bf16, or a larger model id if it fits. 16 GB is more comfortable around 1B–3B. |
| vLLM | Optional sampler for the proposal and solution calls. Grading and the LoRA update still go through Hugging Face, and vLLM is unloaded before training so the two do not split the GPU. Requires CUDA. |

There is no 4-bit / QLoRA path. Larger models need enough memory for a
bf16 or fp16 base plus a small adapter. Multi-GPU is not set up; the
process uses one device.

`OMP_NUM_THREADS` can be set to the core count on CPU.

## How the recorded CPU run was produced

From a clean environment, after `pip install -e .` and a CPU PyTorch wheel:

```bash
rsi-loop run --config configs/cpu_demo.yaml
```

The config is `Qwen/Qwen2.5-0.5B-Instruct`, two generations, two math
proposals and one code proposal per generation, three samples, six LoRA
steps, 96 new tokens, temperature 0.7, float32 on CPU. The blind set is the
built-in four questions and two functions. Artifacts are in
`results/cpu_demo/`. The measured numbers are in the next section. Re-running
will overwrite that directory and, because sampling is stochastic, will not
match token-for-token.

## Measured smoke run

The numbers below are filled in from `results/cpu_demo/metrics.json` after
the run on this repository's build machine. They are a pipeline check on
Qwen2.5-0.5B-Instruct. They are not evidence that the procedure improves a
benchmark, and they are not the figures from the Inkling announcement.

Recorded on the machine that built this repository: 4 CPU cores, no GPU, 28 Nov 2026.

```bash
rsi-loop run --config configs/cpu_demo.yaml
```

`Qwen/Qwen2.5-0.5B-Instruct`, float32, two generations. Wall clock **35.3 seconds**. Rows are from `results/cpu_demo/metrics.json`. The chart is `results/cpu_demo/plot.png`.

| Generation | Decision | Math | Code | Combined | Fresh samples | LoRA steps | Mean loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | baseline | 4/4 | 2/2 | 1.000 | 0 | 0 | — |
| 1 | rollback | 4/4 | 2/2 | 1.000 | 2 | 6 | 0.0113 |
| 2 | rollback | 4/4 | 2/2 | 1.000 | 2 | 6 | 0.0094 |

The base model already answered every built-in item (`FINAL: 13`, `7`, `20`, `8`, and correct `twice` and `negate`). Combined accuracy cannot go above 1, so a candidate has to tie the baseline at best. The gate keeps a checkpoint only on a strict improvement, and both candidates were rolled back. That is the gate doing what it should. It is not an accuracy gain.

Math self-checks that passed, with no answer key:

- Generation 1: "What is 10 - 2?" agreed on 8. "What is 2 + 3?" agreed on 5.
- Generation 2: "What is 12 plus 15?" agreed on 27. "What is 5 + 7?" agreed on 12.

Both code proposals were `hello_world`. The model wrote a function that returns the greeting and a single `assert`. The verifier requires two asserts, so those samples were dropped and no code row was trained.

The adapter did change before each rollback (270,336 trainable parameters):

- Generation 1: LoRA checksum 2869.71 → 2959.05, step loss 0.0358 → 0.0013.
- Generation 2 reloaded the untouched base and attached a new adapter: checksum 2877.29 → 2963.69, step loss 0.0294 → 0.0010.

vLLM was not used. Nothing here was measured on a GPU. A GPU is what you want for a larger model, bf16/fp16, and the optional vLLM sampler. The keep/rollback rule itself does not need one; the dry-run covers a scripted keep followed by a rollback without loading a model.

## Safety

Generated programs run in a child interpreter (`python -I -S`) with a wall
clock timeout, `RLIMIT_CPU`, an address-space cap, a file-size cap, and a
short file-descriptor cap. The child asks for a new network namespace when
the kernel allows it. Imports of `socket`, `subprocess`, `ssl`, `urllib`,
and similar modules are rejected, and `os.system` / `exec*` are patched out.
The parent process environment is not passed through.

Only the function the grader extracted is executed, then the assert lines.
Other top-level statements in the model output are discarded before the
child starts.

This is still a subprocess sandbox, not a virtual machine. A sufficiently
hostile snippet can try to escape the import hook. Treat model output as
untrusted and run the loop inside a container or another account when the
model is not one you trust. Do not point it at a machine that holds
credentials you cannot afford to expose.

## Tests

```bash
pytest
```

The suite stays on CPU. It covers majority vote, the sandbox (including
timeout, blocked imports, and a parent environment variable that must not
leak), code verification, dedupe against the blind set, dry-run keep and
rollback through the CLI, plotting, and a full two-generation loop on a
randomly initialized GPT-2 saved in a temporary directory. That last test
uses real LoRA steps. CI is `.github/workflows/ci.yml`.

## Limitations

- Majority vote can agree on a wrong number. Temperature 0 makes the check
  trivial whenever a number can be parsed, because every sample matches.
- The solver is asked to end with `FINAL:` and an integer. If it does not,
  the grader falls back to the last number in the reply, which can latch
  onto a digit from the reasoning instead of the result.
- Model-written tests can still be weak. The stub check only rejects suites
  that pass when the function returns `None`.
- The loss is the usual causal-LM loss with the prompt tokens masked when
  the tokenizer keeps the prompt as a token prefix. A merge across that
  boundary falls back to training on the whole string.
- The blind set that ships here is four original arithmetic questions and
  two functions. It is a gate for the loop, not GSM8K, MATH, or
  LiveCodeBench.
- The built-in blind set is four arithmetic questions and two functions.
  Qwen2.5-0.5B-Instruct already scores 4/4 and 2/2 on it, so the gate in
  `results/cpu_demo/` had no room to accept an update. A harder JSON set
  is required before a keep would mean anything.
- vLLM was not exercised in CI or in the CPU smoke run. There is no GPU on
  the machine that produced those artifacts.
- Remote code execution from a model repository is off unless you pass
  `--trust-remote-code`.

## License

[MIT](LICENSE). Copyright 2026 Assaf Alassaf.
