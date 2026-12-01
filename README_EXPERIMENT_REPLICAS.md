# 3-seed replication study

The first matrix is one run per setting. This study adds **two new independent
runs** to the eight headline settings, using the existing run as seed 1. That
gives three seeds per setting and a first estimate of run-to-run variance.

**Status: prepared, not submitted.** The cluster is down; nothing is queued.

## Settings

| Setting | Seed 1 (existing) | New seeds | Why it is here |
|---|---:|---|---|
| `verify2 + strict` | 43/87 | 2 | Best measured setting |
| `plan-verify` | 42/87 | 2 | Control and statistically tied alternative |
| `verify2` | 32/87 | 2 | Shows strict verification is the active ingredient |
| `plan-verify + strict` | 35/87 | 2 | Completes the 2×2 |
| `plan-verify + nudge` | 40/87 | 2 | Best simple nudge variant |
| Claude Code | 38/87 | 2 | Best aligned baseline |
| OpenCode | 36/87 | 2 | Aligned baseline |
| Pi | 34/87 | 2 | Aligned baseline |

**Total: 8 settings × 2 new runs = 16 new jobs** (plus the 8 existing runs).

## Design

- Same Terminal-Bench 2.1 task list (87 tasks), model, harness and budgets as
  the existing runs: 32,768 reply tokens, 200,000 context.
- New run IDs use the suffix `-r2` and `-r3`; seed 1 is the existing run with no
  suffix.
- Each job gets a distinct port (32440–32455) and the usual 1× H200,
  16 CPUs, 512G RAM, 100G scratch, 48h walltime.
- The configs are copies of the existing setting configs with only the port and
  comment changed.
- Seed 1 predates the urllib-only HTTP refactor; the new seeds use the stdlib
  transport. That refactor was smoke-tested and the tests pass, but it is not
  the identical code path. If the seeds separate unexpectedly, check that
  first.

## Prepare (already done)

```bash
python3 experiments/settings-runs/make_replica_configs.py
```

This writes 16 configs named `tb21-...-r2_...json` / `-r3_...json`.

Dry-run the submissions:

```bash
bash experiments/settings-runs/submit_replicas.sh
```

It should print 16 `sbatch` commands and submit nothing.

## Run (when the cluster is back)

This is **phase 1** in [`README_RUN_PLAN.md`](README_RUN_PLAN.md):

```bash
bash experiments/settings-runs/run_plan.sh phase1
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase1
```

Each job writes to:

```text
results/tb21-<kind>-<slug>-r<2|3>_terminalbench-2.1_<agent>/
```

## Table

Generate the markdown table with:

```bash
python3 experiments/settings-runs/summarize_replicas.py
```

It reads the existing run as **Run 1** and the new `-r2` / `-r3` runs as
**Run 2 / Run 3**, and reports mean, median, standard deviation and mean errors.
Until the new jobs finish, the new columns show `—`.

Template:

| Setting | Run 1 | Run 2 | Run 3 | Mean | Median | SD | Mean errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| verify2 + strict | 43 | — | — | — | — | — | — |
| plan-verify | 42 | — | — | — | — | — | — |
| verify2 | 32 | — | — | — | — | — | — |
| plan-verify + strict | 35 | — | — | — | — | — | — |
| plan-verify + nudge | 40 | — | — | — | — | — | — |
| Claude Code | 38 | — | — | — | — | — | — |
| OpenCode | 36 | — | — | — | — | — | — |
| Pi | 34 | — | — | — | — | — | — |

## How to read it

- Compare **medians and the spread**, not just the best seed.
- If `verify2 + strict` and `plan-verify` overlap heavily, the current 43 vs 42
  ordering is noise.
- A difference of 1–2 tasks is within the range seen between task flips; treat
  it as unresolved unless the three seeds separate cleanly.
- The baseline columns answer a separate question: whether the aligned 32k/200k
  budgets reproduce Claude ≈ 38, OpenCode ≈ 36, Pi ≈ 34.

## Reproducibility

- Configs: `experiments/settings-runs/tb21-*-r[23]_*.json`
- Generator: `experiments/settings-runs/make_replica_configs.py`
- Launcher: `experiments/settings-runs/submit_replicas.sh`
- Summariser: `experiments/settings-runs/summarize_replicas.py`
- Launcher script: `experiments/slurm/mini-settings-run.sh`
