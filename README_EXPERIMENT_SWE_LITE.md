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

Each job:

```text
1x H200, 16 CPUs, 512G RAM, 800G node-local scratch, 72h
```

The 800G scratch is deliberate; see the quota section below.

## Storage and quota

Current home usage was reported as:

```text
/hx2-weka/home/nr1713   752.37 GB used   1.00 TB soft   10.00 TB hard   (75%)
```

Measured SWE-bench sizes from the existing five-instance runs:

```text
SWE SIFs:    ~1.3 GB per instance  -> ~385 GB for the full Lite split
Trial data:  ~0.7 GB per trial      -> ~210 GB per agent if kept
```

So the full run can add roughly **0.6–1.5 TB** depending on what is kept and
whether SIFs are cached on home. That would cross the 1 TB soft limit but stay
far below the 10 TB hard limit; the 14-day grace period would be enough to
prune it.

Recommendation: **do not put the SIFs or testbeds on home.** The prepared
launcher uses node-local scratch:

- SIF cache: `$SLURM_TMPDIR/swe-sif`
- Apptainer temp/cache: `$SLURM_TMPDIR/apptainer-*`
- trials/results: `$SLURM_TMPDIR/results`
- only summaries, metrics, predictions and patches are copied back to
  `results/<run-id>`.

With this layout, home grows by a few GB at most, and the 1 TB soft limit is not
at risk. The launcher refuses to start unless the scratch has at least 600 GiB
free.

If you deliberately want a shared home cache instead, expect roughly **+385 GB**
for SIFs, which is ~1.14 TB total: over soft by ~140 GB, well under hard. That is
acceptable for a short campaign with cleanup, but it is unnecessary while the
scratch path is available.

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

Dry-run:

```bash
bash experiments/settings-runs/submit_swe_lite_full.sh
# 4 sbatch commands, nothing submitted
```

Submit when the cluster is back:

```bash
SUBMIT=1 bash experiments/settings-runs/submit_swe_lite_full.sh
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

## After the run

Summaries and predictions are already copied back. To free the SIF cache and
any testbeds that may still be on home from older runs:

```bash
MODE=light DRY_RUN=0 CONFIRM=yes benchmarks/scripts/prune_benchmark_storage.sh
```

If the SWE SIFs were cached on home rather than scratch:

```bash
MODE=after-swe DRY_RUN=0 CONFIRM=yes benchmarks/scripts/prune_benchmark_storage.sh
```

## Files

- Template: `experiments/settings-runs/swe_lite_full_aligned.json`
- Job: `experiments/slurm/swe-lite-full-agent.sh`
- Submit: `experiments/settings-runs/submit_swe_lite_full.sh`
- Prune: `benchmarks/scripts/prune_benchmark_storage.sh`

## Caveats

- The dataset and images are pulled at job start; the first minutes are image
  preparation, not agent time.
- `max_workers: 1` matches the earlier SWE runs. Four agents × 300 instances is
  a long campaign; the 72h walltime is deliberate. If an agent finishes early,
  its job exits and frees the node.
- The cluster upgrade may change the scratch/GRES configuration; check that
  `--gres=scratch:800g` is still accepted before submitting.
- These are full 300-instance runs, not the five-instance smoke set.
