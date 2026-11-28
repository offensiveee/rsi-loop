<img src="docs/assets/hero.svg" alt="rsi-loop: propose, verify, tune, and gate a small language model" width="100%">

[![tests](https://img.shields.io/github/actions/workflow/status/offensiveee/rsi-loop/ci.yml?style=flat-square&label=tests)](https://github.com/offensiveee/rsi-loop/actions)
[![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![pytest](https://img.shields.io/badge/tests-pytest-0A7?style=flat-square)](https://github.com/offensiveee/rsi-loop/actions)

**A local loop that lets a small causal language model write its own practice problems, check them without a teacher, and keep a LoRA checkpoint only when a held-out score goes up.**

**Headline result.** On 4 CPU cores and no GPU, `Qwen/Qwen2.5-0.5B-Instruct` raised GSM8K pass@1 from **6/24 to 7/24** after one kept generation (combined **0.4375 → 0.4583**). HumanEval stayed **5/8**. The next generation fell to 5/24 and 4/8 and was rolled back. Logs: [`results/experiment_cpu/`](results/experiment_cpu).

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

This repository is an original implementation: a LoRA self-training loop for ordinary causal language models. The training rows come from the model itself. The scores in the table below were measured with this codebase.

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

The headline run is `python scripts/run_experiment.py --config configs/experiment_cpu.yaml` on this repository's build machine: 4 CPU cores, no NVIDIA GPU, float32. Model: `Qwen/Qwen2.5-0.5B-Instruct`. Blind set: GSM8K test questions 0–23 and HumanEval tasks 0–7, loaded from Hugging Face (`fallback: false` in `blind_set.json`). Held-out answers use up to 384 new tokens. The script ran for 1621 seconds and wrote [`results/experiment_cpu/experiment.json`](results/experiment_cpu/experiment.json).

| Generation | Decision | GSM8K pass@1 | HumanEval pass@1 | Combined | Proposed | Verified | Deduped | Trained | Mean loss | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | baseline | 6/24 (0.250) | 5/8 (0.625) | 0.4375 | 0 | 0 | 0 | 0 | — | 374.3 |
| 1 | **keep** | 7/24 (0.292) | 5/8 (0.625) | 0.4583 | 5 | 8 | 8 | 8 | 0.2775 | 543.0 |
| 2 | rollback | 5/24 (0.208) | 4/8 (0.500) | 0.3542 | 5 | 8 | 8 | 8 | 0.1391 | 560.4 |
| 3 | train_failed | 7/24 (0.292) | 5/8 (0.625) | 0.4583 | 4 | 6 | 6 | 0 | — | 139.4 |

Combined is the unweighted mean of the two pass@1 rates. Generation 1 is the only accepted update: GSM8K went from 6/24 to 7/24 and HumanEval stayed 5/8, so combined rose from 0.4375 to 0.4583. The GSM8K change was a swap, not a clean sweep: items 4, 7, and 10 became correct and items 3 and 6 became incorrect. HumanEval stayed correct on tasks 0, 2, 3, 4, and 7.

Generation 2 kept training from that adapter for another 24 steps (mean loss 0.1391, 540,672 trainable parameters on generation 1, checksum 5748.94 to 6049.83). Held-out GSM8K fell to 5/24 and HumanEval to 4/8, so the candidate was rolled back to generation 1.

Generation 3 collected 6 new verified rows and then failed before any weight update (`LoRA attached no trainable parameters` after the rollback reload). It did not run a new held-out grade. The 7/24 and 5/8 in that row are the standing accepted score, copied forward. The reload path now marks LoRA weights trainable again; that fix is in the code and was not part of this logged run.

![Held-out accuracy by generation](docs/assets/accuracy.png)

![Self-generated data funnel](docs/assets/funnel.png)

![LoRA training loss](docs/assets/loss.png)

![Generation log](docs/assets/summary.png)

Two earlier CPU runs are still in the tree. On the 4-question toy set, [`results/cpu_demo/`](results/cpu_demo) scored 4/4 and 2/2 and rolled both updates back. On GSM8K's first 8 items plus HumanEval's first 4, with a 128-token cap, [`results/hard_cpu/`](results/hard_cpu) scored 0/8 and 3/4 and also rolled both updates back. Those caps hid answers; the 384-token run above is the one that moved a held-out count.

vLLM was not used. No number in this section was measured on a GPU.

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

One command for the logged experiment. It needs the datasets extra and a network path to Hugging Face the first time:

```bash
pip install 'rsi-loop[datasets]'
python scripts/run_experiment.py --config configs/experiment_cpu.yaml
```

Rebuild the figures from a finished log without another training run:

```bash
python scripts/run_experiment.py --from-logs results/experiment_cpu
```

`OMP_NUM_THREADS` can be set to the core count. If the Hub cannot be reached, the same spec falls back to the packaged multi-step set in `src/rsi_loop/data/hard_offline.json` and records that in `blind_set.json`.

### Single GPU

```bash
rsi-loop run --config configs/single_gpu.yaml
```

`device: auto` and `dtype: auto` select CUDA and bfloat16 when the GPU supports it. The machine that produced `results/experiment_cpu/` had no NVIDIA GPU, so that run is CPU float32. An 8 GB GPU is enough for the 0.5B model. Around 1B–3B is more comfortable at 16 GB. Swap `model_id` for another causal LM if it fits. There is no 4-bit path, and the process uses one device.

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
  experiment.json       pass@1, funnel counts, loss, wall time, decision
  accuracy.png/.svg     held-out pass@1 and the baseline line
  funnel.png/.svg       proposed, verified, deduped, trained
  loss.png/.svg         per-step LoRA loss
  summary.png/.svg      the generation table as a figure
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
| `max_new_tokens` | `128` | Cap on proposals and self-generated solutions |
| `eval_max_new_tokens` | `0` | Cap on held-out answers. `0` uses `max_new_tokens` |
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
configs/             experiment, CPU demos, single-GPU start
scripts/run_experiment.py   one-command run, then rebuild charts from the logs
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
- Majority answers on self-written problems can be wrong, and training on them can lower the held-out score. Generation 2 of the logged run did that and was rolled back.
- The solver is asked to end with `FINAL:` and an integer. If it does not, the grader uses the last number in the reply.
- The accepted gain is one GSM8K item on a 24-question slice (6/24 to 7/24), with three new corrects and two new misses. That is a real change in greedy outputs, and it is a small one.
- Generation 3 of that run did not train: after the rollback reload, the adapter had no trainable tensors. The code now turns those tensors back on. The log was not re-run after the fix.
- Model-written tests can still be weak. The stub check rejects suites that pass when the function returns `None`, and a single assert is not enough.
- The built-in toy set is already solved by this 0.5B model (4/4 and 2/2). Use a Hub split when you want a score that can still rise.
- vLLM was not exercised. This machine had no GPU.

## Roadmap

- A measured GPU run, including the optional vLLM sampler, on a larger instruct or math model.
- More than 24 GSM8K items, so a one-item swing is a smaller fraction of the slice.
- Optional 4-bit loading for models that do not fit in bf16.
- A code proposer that more reliably emits two asserts, so code rows enter the training file.

## Citation

```bibtex
@software{alassaf2026rsiloop,
  author = {Alassaf, Assaf},
  title  = {rsi-loop},
  year   = {2026},
  url    = {https://github.com/offensiveee/rsi-loop}
}
```

### Related work

These papers are the public sources for the ideas this loop uses: self-generated training data, filtered self-training, low-rank updates, and the two held-out sets in the measured run. arXiv ids were checked against the papers' abstract pages.

```bibtex
@inproceedings{zelikman2022star,
  author    = {Zelikman, E. and Wu, Yuhuai and Mu, Jesse and Goodman, Noah D.},
  title     = {{STaR}: Bootstrapping Reasoning With Reasoning},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022},
  eprint    = {2203.14465},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2203.14465}
}

@inproceedings{wang2023selfinstruct,
  author    = {Wang, Yizhong and Kordi, Yeganeh and Mishra, Swaroop and Liu, Alisa
               and Smith, Noah A. and Khashabi, Daniel and Hajishirzi, Hannaneh},
  title     = {Self-Instruct: Aligning Language Models with Self-Generated Instructions},
  booktitle = {Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics},
  year      = {2023},
  eprint    = {2212.10560},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2212.10560}
}

@article{gulcehre2023rest,
  author  = {Gulcehre, Caglar and Le Paine, Tom and Srinivasan, Srivatsan
             and Konyushkova, Ksenia and Weerts, Lotte and Sharma, Abhishek
             and Siddhant, Aditya and Ahern, Alex and Wang, Miaosen and Gu, Chenjie
             and Macherey, Wolfgang and Doucet, Arnaud and Firat, Orhan and de Freitas, Nando},
  title   = {Reinforced Self-Training ({ReST}) for Language Modeling},
  year    = {2023},
  eprint  = {2308.08998},
  archivePrefix = {arXiv},
  url     = {https://arxiv.org/abs/2308.08998}
}

@inproceedings{hu2022lora,
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan
               and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  title     = {{LoRA}: Low-Rank Adaptation of Large Language Models},
  booktitle = {International Conference on Learning Representations},
  year      = {2022},
  eprint    = {2106.09685},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2106.09685}
}

@inproceedings{zhao2025absolutezero,
  author    = {Zhao, Andrew and Wu, Yiran and Yue, Yang and Wu, Tong and Xu, Quentin
               and Lin, Matthieu and Wang, Shenzhi and Wu, Qingyun and Zheng, Zilong
               and Huang, Gao},
  title     = {Absolute Zero: Reinforced Self-play Reasoning with Zero Data},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025},
  eprint    = {2505.03335},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2505.03335}
}

@article{cobbe2021gsm8k,
  author  = {Cobbe, Karl and Kosaraju, Vineet and Bavarian, Mohammad and Chen, Mark
             and Jun, Heewoo and Kaiser, Lukasz and Plappert, Matthias and Tworek, Jerry
             and Hilton, Jacob and Nakano, Reiichiro and Hesse, Christopher and Schulman, John},
  title   = {Training Verifiers to Solve Math Word Problems},
  year    = {2021},
  eprint  = {2110.14168},
  archivePrefix = {arXiv},
  url     = {https://arxiv.org/abs/2110.14168}
}

@article{chen2021humaneval,
  author  = {Chen, Mark and Tworek, Jerry and Jun, Heewoo and Yuan, Qiming
             and Pinto, Henrique Ponde de Oliveira and Kaplan, Jared and Edwards, Harri
             and Burda, Yuri and Joseph, Nicholas and Brockman, Greg and others},
  title   = {Evaluating Large Language Models Trained on Code},
  year    = {2021},
  eprint  = {2107.03374},
  archivePrefix = {arXiv},
  url     = {https://arxiv.org/abs/2107.03374}
}
```

## License

[MIT](LICENSE). Copyright 2026 Assaf Alassaf.
