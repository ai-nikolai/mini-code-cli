# SWE-bench Lite full run

Prepared, not submitted. The cluster is upgrading this week, so no jobs are
queued.

## What is prepared

Full **SWE-bench Lite** (`SWE-bench/SWE-bench_Lite`, 300 instances, no task
drops) for four agents, one job each:

| Agent | Setting | Port |
|---|---|---:|
| mini-code | `swe-plan-verify2-strict` | 32480 |
| Claude Code | `bypass-permissions` | 32481 |
| Pi | `all-tools` | 32482 |
| OpenCode | `default` | 32483 |

Budgets are the aligned ones: 32,768 reply tokens, 200,000 context. The
mini-code package is the checkout's `mini_code_cli`.

Each agent job:

```text
1× H200, 16 CPUs, 512G RAM, 400G node-local scratch, 48h
```

The scratch now only holds trial workspaces and Apptainer temp; the 300 SIFs are
prebuilt once on home.

## Two phases

### Phase 1 — prepare all 300 SIFs (one CPU job)

```text
job: experiments/slurm/swe-lite-prepare-sifs.sh
1× 8 CPUs, 64G RAM, 48h, small partition
writes: benchmarks/runs/_cache/swe-sif/swe-*.sif
```

This deliberately puts about **385 GB** of SWE-bench Lite SIFs in the home
cache. The four agent jobs then reuse that cache instead of pulling 300 images
each.

### Phase 2 — four agent jobs

Each job checks that the home cache has **300 `swe-*.sif` files** before it
starts. If the count is lower, it exits and tells you to run the preparation
job. Trial workspaces and Apptainer temp go to `$SLURM_TMPDIR`; only summaries,
metrics, predictions and patches are copied to `results/`.

## Storage and quota

Current home usage:

```text
/hx2-weka/home/nr1713   752.37 GB used   1.00 TB soft   10.00 TB hard   (75%)
```

Measured SWE-bench sizes:

```text
SWE SIFs:    ~1.3 GB per instance  -> ~385 GB for the full Lite split
Trial data:  ~0.7 GB per trial      -> ~210 GB per agent (kept on scratch)
```

The prepared SIF cache intentionally crosses the soft limit:

```text
752 GB + 385 GB ≈ 1.14 TB
```

That is about **140 GB over the 1 TB soft limit**, but far below the **10 TB hard
limit** and well inside the 14-day grace period. The trial workspaces stay on
scratch, so the home tree does not grow by another few hundred GB.

After phase 4 (which also reuses these SIFs), free the cache to return below
soft:

```bash
MODE=after-swe DRY_RUN=0 CONFIRM=yes \
    benchmarks/scripts/prune_benchmark_storage.sh
```

That removes the `swe-*.sif` files but keeps summaries, predictions and patches.

## Before submitting

Optional cleanup of old trial workspaces (dry-run first):

```bash
benchmarks/scripts/prune_benchmark_storage.sh
DRY_RUN=0 CONFIRM=yes benchmarks/scripts/prune_benchmark_storage.sh
```

That removes old `testbed/`, `eval/`, `agent-tools/`, `pulls/` and `.scratch/`
trees while keeping summaries, predictions and patches. Do **not** run
`MODE=after-tb` unless you are willing to rebuild the Terminal-Bench SIFs for
the prepared ablation jobs.

## Submit

This is **phase 2** in [`README_RUN_PLAN.md`](README_RUN_PLAN.md), after the TB
seed replication has finished.

### 1. Prepare the SIFs

```bash
bash experiments/settings-runs/run_plan.sh phase2-sifs
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase2-sifs
```

It is a CPU job on `small`; no GPU. When it finishes:

```bash
find benchmarks/runs/_cache/swe-sif -maxdepth 1 -name 'swe-*.sif' | wc -l
# 300
du -sh benchmarks/runs/_cache/swe-sif
# ~385G
```

The prep job is resumable: it skips SIFs that are already present, so a failed
or interrupted pull can be submitted again.

### 2. Submit the four agent jobs

```bash
bash experiments/settings-runs/run_plan.sh phase2-runs
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase2-runs
```

Monitor:

```bash
squeue -u "$USER" -o "%.9i %.30j %.9T %.10M %.12R"
tail -f experiments/logs/swe_lite_*_mini-code.out
```

Logs:

```text
experiments/logs/swe_lite_<jobid>_<agent>.out/.err
experiments/logs/server_<jobid>_<run-id>.log
```

Results copied home:

```text
results/swe-lite-full-mini-code/
results/swe-lite-full-claude-code/
results/swe-lite-full-pi/
results/swe-lite-full-opencode/
```

## After phase 4

Summaries, predictions and patches are already copied back. If the multi-model
set (phase 4) is still to come, keep the SIF cache until it finishes. Then free
the home SIF cache (and any old testbeds) to return below the soft quota:

```bash
MODE=after-swe DRY_RUN=0 CONFIRM=yes \
    benchmarks/scripts/prune_benchmark_storage.sh
MODE=light DRY_RUN=0 CONFIRM=yes \
    benchmarks/scripts/prune_benchmark_storage.sh
```

## Files

- Template: `experiments/settings-runs/swe_lite_full_aligned.json`
- SIF preparation job: `experiments/slurm/swe-lite-prepare-sifs.sh`
- Agent job: `experiments/slurm/swe-lite-full-agent.sh`
- Submit: `experiments/settings-runs/submit_swe_lite_full.sh`
- Prune: `benchmarks/scripts/prune_benchmark_storage.sh`

## Caveats

- Phase 1 pulls the dataset and all 300 images once. The four agent jobs then
  start from the prebuilt cache.
- The agent jobs refuse to start unless the cache has 300 `swe-*.sif` files.
- `max_workers: 1` matches the earlier SWE runs. The walltime is 48h per agent;
  if an agent finishes early, its job exits and frees the node.
- The cluster upgrade may change the scratch/GRES configuration; check that
  `--gres=scratch:400g` is still accepted before submitting.
- These are full 300-instance runs, not the five-instance smoke set.
