# Complete ablation sets 1 and 2

Two small prepared campaigns that finish the ablation story:

- **complete_ablations_1** — the four missing cells of the
  strategy × strict × todos × prompt-change grid.
- **complete_ablations_2** — the missing reply/context budget cells on the
  plan-verify control.

They are **prepared, not submitted**. The cluster is down; nothing is queued.

## complete_ablations_1

| Slug | Setting | Port | Purpose |
|---|---|---:|---|
| `ca1-01-verify-todos` | `swe-plan-verify-todos` | 32460 | plan-verify + todos |
| `ca1-02-verify-todos-pc` | `swe-plan-verify-todos-prompt-change` | 32461 | plan-verify + todos + prompt-change |
| `ca1-03-verify-strict-todos-pc` | `swe-plan-verify-strict-todos-prompt-change` | 32462 | plan-verify + strict + todos + prompt-change |
| `ca1-04-verify2-todos-pc` | `swe-plan-verify2-todos-prompt-change` | 32463 | verify2 + todos + prompt-change |

With these four, every strategy × strict × todos × prompt-change cell is
measured once.

## complete_ablations_2

Budget 2×2 on the **plan-verify** control, so it lines up with the old 36/87
run and the current 42/87 control:

| Slug | Setting | Reply | Context | Port |
|---|---|---:|---:|---:|
| `ca2-01-8k-200k` | `swe-plan-verify-8k-200k` | 8k | 200k | 32470 |
| `ca2-02-32k-131k` | `swe-plan-verify-32k-131k` | 32k | 131k | 32471 |
| `ca2-03-8k-131k` | `swe-plan-verify-8k-131k` | 8k | 131k | 32472 |
| existing | `swe-plan-verify` | 32k | 200k | 42/87 |

The 8k/131k cell reproduces the old budgets on the **new CLI**; it is still not
the old run, because the old run also had a 6× agent timeout, 16GB memory
override, 2× verifier timeout and two concurrent trials.

## Prepare

```bash
cd /hx2-weka/home/nr1713/mini-code-cli
python3 experiments/settings-runs/make_complete_ablation_configs.py
```

This writes seven configs:

```text
tb21-settings-ca1-*.json   (4)
tb21-settings-ca2-*.json   (3)
```

Dry-run:

```bash
bash experiments/settings-runs/complete_ablations_1.sh
bash experiments/settings-runs/complete_ablations_2.sh
```

Each prints its `sbatch` commands and submits nothing.

## Submit

These are **phase 3** in [`README_RUN_PLAN.md`](README_RUN_PLAN.md): run them
after the SWE-bench Lite campaign and the multi-model set (phase 4) have
finished.

```bash
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase3
```

Or individually:

```bash
SUBMIT=1 bash experiments/settings-runs/complete_ablations_1.sh
SUBMIT=1 bash experiments/settings-runs/complete_ablations_2.sh
```

That is **7 jobs**:

```text
complete_ablations_1  4
complete_ablations_2  3
```

## Results

```bash
python3 experiments/settings-runs/summarize_complete_ablations.py
```

It prints both tables. Missing runs show `—`.

### complete_ablations_1

| Setting | Resolved | Errors | Mean s |
|---|---:|---:|---:|
| plan-verify + todos | — | — | — |
| plan-verify + todos + prompt-change | — | — | — |
| plan-verify + strict + todos + prompt-change | — | — | — |
| verify2 + todos + prompt-change | — | — | — |

### complete_ablations_2

| Budget cell | Resolved | Errors | Mean s |
|---|---:|---:|---:|
| 8k reply / 200k context | — | — | — |
| 32k reply / 131k context | — | — | — |
| 8k reply / 131k context | — | — | — |

| Reply \ Context | 131k | 200k |
|---|---:|---:|
| 8k | — | — |
| 32k | — | 42 |

## Reproducibility

- Generator: `experiments/settings-runs/make_complete_ablation_configs.py`
- Launchers: `experiments/settings-runs/complete_ablations_1.sh`,
  `experiments/settings-runs/complete_ablations_2.sh`
- Phase coordinator: `experiments/settings-runs/run_plan.sh` (`phase3`)
- Summariser: `experiments/settings-runs/summarize_complete_ablations.py`
- Presets: `benchmarks/agents/mini_code.py`
- Job script: `experiments/slurm/mini-settings-run.sh`
