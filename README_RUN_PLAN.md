# Run plan after the cluster upgrade

The prepared campaigns are run in four phases, in this order:

| Phase | What | Jobs |
|---|---|---:|
| 1 | TB multi-seed replication | 16 |
| 2a | SWE-bench Lite SIF preparation | 1 CPU |
| 2b | SWE-bench Lite agents | 4 GPU |
| 4 | Minimal multi-model set | 16 |
| 3 | Extra TB ablations | 7 |

Phase 4 is deliberately before phase 3: it reuses the SWE-bench Lite SIF cache
from phase 2a. Phase 3 is TB-only and can run afterwards. The ablations can also
be repeated on SWE-bench Lite later; those configs are not prepared yet.

The coordinator is deliberately manual — it does not chain phases with Slurm
dependencies. Run a phase, inspect the result, then run the next. Everything
defaults to a dry run; `SUBMIT=1` is required.

```bash
cd /hx2-weka/home/nr1713/mini-code-cli
```

## Schedule everything at once

The whole chain can be submitted with Slurm dependencies:

```bash
SUBMIT=1 bash experiments/settings-runs/schedule_all.sh
```

It submits 44 jobs:

- 16 TB seed jobs;
- 1 SWE SIF preparation job, `afterany` all 16 seeds;
- 4 SWE agent jobs, `afterany` the SIF preparation;
- 16 multi-model jobs, `afterany` the 4 SWE runs;
- 7 ablation jobs, `afterany` the 16 multi-model jobs.

`afterany` is deliberate: campaign jobs can exit `rc=2` when individual tasks
fail while the summary is still complete. The SWE agent jobs themselves check
for all 300 SIFs, so an incomplete preparation fails visibly rather than
silently.

To resume only the dependent phases after phase 1 is already queued:

```bash
PHASE1_IDS="1889152:1889153:..." \
SUBMIT=1 bash experiments/settings-runs/schedule_all.sh
```

## Phase 0 — pre-flight

```bash
git status -sb
python3 scripts/lint.py
python3 -m unittest discover -s tests -p "test_*.py"
python3 -m unittest discover -s benchmarks/tests -t . -p "test_*.py"

# optional: free old trial workspaces
benchmarks/scripts/prune_benchmark_storage.sh
```

Check the cluster is actually accepting jobs:

```bash
sinfo -p gpu -o "%P %D %t %C"
squeue -p gpu -t PENDING | wc -l
```

## Phase 1 — TB multi-seed (16 jobs)

Eight settings, two new seeds each; the existing run is seed 1.

```bash
bash experiments/settings-runs/run_plan.sh phase1          # dry run
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase1
```

Gate before phase 2:

```bash
squeue -u "$USER" -n settings_...    # all seed jobs gone
python3 experiments/settings-runs/summarize_replicas.py
```

Expect the table to have Run 2 and Run 3 filled for all eight settings.

## Phase 2a — SWE-bench Lite SIFs (1 CPU job)

```bash
bash experiments/settings-runs/run_plan.sh phase2-sifs     # dry run
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase2-sifs
```

This job writes about 385 GB into:

```text
benchmarks/runs/_cache/swe-sif
```

That intentionally crosses the 1 TB soft home quota (total ≈ 1.14 TB), but
stays far below the 10 TB hard limit. The 14-day grace period covers cleanup.

Gate before phase 2b:

```bash
find benchmarks/runs/_cache/swe-sif -maxdepth 1 -name 'swe-*.sif' | wc -l
# 300
```

If the prep job failed partway, submit it again; it skips existing SIFs.

## Phase 2b — SWE-bench Lite agents (4 GPU jobs)

```bash
bash experiments/settings-runs/run_plan.sh phase2-runs      # dry run
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase2-runs
```

Each job refuses to start unless the cache has 300 SIFs. Scratch is 400G per
job for testbeds/temp; only summaries, predictions and patches are copied back
to `results/`.

If phase 4 is next, **do not free the SWE SIF cache yet** — phase 4 reuses it.
Otherwise:

```bash
MODE=after-swe DRY_RUN=0 CONFIRM=yes \
    benchmarks/scripts/prune_benchmark_storage.sh
```

That returns home usage below the soft limit.

## Phase 4 — minimal multi-model set (16 jobs)

Runs after phase 2 and before phase 3. Two extra models, each with the best
mini-code setting plus three baselines, on both benchmarks:

```text
Qwen/Qwen3-Coder-30B-A3B-Instruct
ornith-ai/Ornith-1.5-9B
```

```bash
bash experiments/settings-runs/run_plan.sh phase4           # dry run
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase4
```

This needs the phase-2a SWE SIF cache. See
[`README_EXPERIMENT_MULTIMODEL.md`](README_EXPERIMENT_MULTIMODEL.md).

After phase 4, free the SIF cache as above, then run phase 3.

## Phase 3 — extra TB ablations (7 jobs)

Runs after phase 4:

```bash
bash experiments/settings-runs/run_plan.sh phase3           # dry run
SUBMIT=1 bash experiments/settings-runs/run_plan.sh phase3
```

This submits:

- `complete_ablations_1` — 4 runs finishing the 2⁴ grid;
- `complete_ablations_2` — 3 reply/context budget cells.

Summarise with:

```bash
python3 experiments/settings-runs/summarize_complete_ablations.py
```

## Later — ablations on SWE-bench Lite

The ablation presets currently point at Terminal-Bench. Running the same
ablations on SWE-bench Lite requires a second config/template and is not
prepared yet. Treat it as a follow-up after the four SWE-bench Lite agent runs.

## Monitoring

```bash
squeue -u "$USER" -o "%.9i %.40j %.9T %.10M %.12R"
tail -f experiments/logs/bench_*.out
tail -f experiments/logs/swe_lite_*.out
```

Stop conditions:

- a job fails before any trial: read the log before resubmitting;
- the SWE SIF count is below 300: rerun phase 2a;
- home usage approaches the hard limit: prune with
  `benchmarks/scripts/prune_benchmark_storage.sh`.

## Cluster caveat

The upgrade notice says jobs will not run and access may be interrupted. Do not
submit until the scheduler is back and accepts a test job. After the upgrade,
re-check the partition/GRES names (`gpu`, `scratch`) before submitting phase 1.
