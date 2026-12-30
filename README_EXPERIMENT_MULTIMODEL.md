# Minimal multi-model set

Prepared, not submitted. Phase 4 of [`README_RUN_PLAN.md`](README_RUN_PLAN.md);
it runs after the SWE-bench Lite campaign and **before** the extra ablations
(phase 3), because it reuses the SWE Lite SIF cache.

Two additional local models, each with the same four runs per benchmark:

```text
2 models × 2 benchmarks × 4 agents = 16 jobs
```

Per benchmark/model:

- mini-code `plan-verify2 + strict` (the best setting);
- Claude Code `bypass-permissions`;
- Pi `all-tools`;
- OpenCode `default`.

Benchmarks:

- Terminal-Bench 2.1 (87 tasks);
- SWE-bench Lite full (300 instances).

## Models

| Model | Why | Size | Served with |
|---|---|---:|---|
| **Qwen/Qwen3-Coder-30B-A3B-Instruct** | Coding-tuned 30B MoE, already downloaded, fits one H200 | 83G | 1 GPU, `qwen3_coder` tool parser, no reasoning parser |
| **ornith-ai/Ornith-1.5-9B** | Same family as the current 35B, smaller; tests size scaling | 19G | 1 GPU, `qwen3_xml` + `qwen3` reasoning |

Both are already in the HuggingFace cache, so no new model download is needed.

Not chosen:

- **Ornith-1.5-397B-FP8** — only metadata is cached (no weights), and it needs
  multiple H200s; not a minimal comparison.
- **Qwen3-0.6B** — already cached but too small to be a meaningful coding
  baseline. Could be a cheap sanity check, not a result.

## Jobs

Ports `32500–32515`:

| Model | Benchmark | Agents |
|---|---|---|
| Qwen3-Coder-30B | TB 2.1 | mini-code, Claude Code, Pi, OpenCode |
| Qwen3-Coder-30B | SWE Lite | mini-code, Claude Code, Pi, OpenCode |
| Ornith-1.5-9B | TB 2.1 | mini-code, Claude Code, Pi, OpenCode |
| Ornith-1.5-9B | SWE Lite | mini-code, Claude Code, Pi, OpenCode |

Each job:

```text
1× H200 · 16 CPUs · 512G RAM · 400G scratch · 48h
```

All runs use the aligned 32k reply / 200k context budgets.

## Requirements

- TB 2.1: uses the existing Terminal-Bench SIF cache; no preparation needed.
- SWE Lite: **requires the 300 prebuilt SIFs from phase 2a**. If you pruned them,
  rerun phase 2a first:

```bash
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase2-sifs
```

Do **not** run the `MODE=after-swe` cleanup until after phase 4.

## Submit

```bash
bash experiments/settings-runs/run_plan.sh phase4       # dry run, 16 jobs
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase4
```

The generated job names are:

```text
mm_<model>_<tb|swe>_<agent>
```

Results land under:

```text
results/multimodel-qwen3-coder-30b-<tb|swe>-<agent>/
results/multimodel-ornith-9b-<tb|swe>-<agent>/
```

## Model-specific notes

- **Qwen3-Coder** uses vLLM's `qwen3_coder` tool parser and no reasoning parser.
- **Ornith-9B** uses `qwen3_xml` and the `qwen3` reasoning parser.
- Both servers are started with `--max-model-len 262144`.
- The Claude Code adapter talks to the same vLLM server through the
  Anthropic-compatible path used by the existing baselines. If that path is not
  supported for a model, only the Claude baseline fails; the other three runs
  are independent.

## Files

- TB template: `experiments/settings-runs/tb21_multimodel_template.json`
- SWE template: `experiments/settings-runs/swe_lite_full_multimodel_template.json`
- Job script: `experiments/slurm/model-bench-agent.sh`
- Submit: `experiments/settings-runs/submit_multimodel_minimal.sh`
- Phase entry point: `experiments/settings-runs/run_plan.sh phase4`
