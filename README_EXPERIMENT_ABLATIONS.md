# Experiment ablations: Terminal-Bench 2.1

This is the results write-up for the mini-code planning/verification ablation on
Terminal-Bench 2.1. It complements `README_EXPERIMENTS.md` (which explains the
setting names) with the measured effects.

## Setup

- **Dataset:** Terminal-Bench 2.1, **87 tasks** after excluding
  `qemu-startup` and `qemu-alpine-ssh` (Apptainer musl/fakeroot limitation).
- **Model:** `ornith-ai/Ornith-1.5-35B-A3B` served by vLLM.
- **Harness:** Harbor + Apptainer, `n_concurrent=1`, task-native timeouts.
- **Budget for the aligned runs:** 32,768 reply tokens, 200,000 context tokens,
  temperature 0.6, 600 s tool/LLM timeouts.
- **Metric:** resolved tasks out of 87. Task-level failures (agent timeouts,
  verifier setup errors) count as unresolved.
- **Design:** one run per setting; no repeated seeds. Treat differences of a few
  tasks as noise unless the task-flip analysis below says otherwise.

## Old vs new CLI (not a clean ablation)

The old plan-verify run used a much more generous environment:

| | Old run (`c930e0d`) | New control |
|---|---|---|
| Score | 36/87 | **42/87** |
| Reply budget | 8,192 | 32,768 |
| Context budget | 131,072 | 200,000 |
| Agent timeout | native × 6 | native |
| Container memory | 16 GB override | task-native |
| Verifier timeout | × 2 | native |
| Concurrency | 2 | 1 |

The +6 control improvement therefore comes from the shared CLI/harness fixes
(32k reply, 200k context, truncation retries, compaction fallback, shell-output
cap, verifier fixes), not from the planning strategy. It is not a controlled
comparison of one variable.

## Planning strategy × strict verification

| | `--strict-verify` off | `--strict-verify` on |
|---|---:|---:|
| `plan-verify` | **42/87** | 35/87 |
| `plan-verify2` | 32/87 | **43/87** |

This is the clearest interaction in the matrix:

- strict **helps** verify2: 32 → 43 (**+11**, 17 gained / 6 lost, McNemar
  p=0.035);
- strict **hurts** plan-verify: 42 → 35 (−7, 6 gained / 13 lost, p=0.167).

`verify2 + strict` is the best measured setting at **43/87**, but its lead over
the control is one task (10 gained / 9 lost, p=1.000). The robust finding is
that strict verification is what makes verify2 work, not verify2 alone.

## Modifier ablations

### Dynamic todo tracking

| | todos off | todos on |
|---|---:|---:|
| `verify2` | 32/87 | **37/87** |
| `verify2 + strict` | **43/87** | 32/87 |

Todos help verify2 alone (+5, 14 gained / 9 lost, p=0.405) but hurt
verify2+strict sharply (−11, 5 gained / 16 lost, **p=0.027**). The interaction
matters more than the main effect.

### Runtime recovery (`prompt-change`)

| Base setting | Off | On |
|---|---:|---:|
| `plan-verify` | **42/87** | 32/87 |
| `plan-verify + strict` | 35/87 | 35/87 |
| `verify2` | 32/87 | **35/87** |
| `verify2 + strict` | **43/87** | 39/87 |
| `verify2 + strict + todos` | 32/87 | **39/87** |

No prompt-change variant beats `verify2 + strict` (43). The apparent gains and
losses are mostly task flips: verify2 32→35 (15/12, p=0.701), verify2+strict
43→39 (8/12, p=0.503), todos 32→39 (14/7, p=0.189). Prompt-change appears to
partly offset the todos penalty, but not enough to reach the best cell.

### Truncated-reply nudge

| Base setting | Off | On |
|---|---:|---:|
| `plan-verify` | **42/87** | 40/87 |
| `verify2 + prompt-change + strict + todos` | 39/87 | **40/87** |

The nudge is not a significant win: plan-verify 42→40 (9 gained / 11 lost,
p=0.824) and the all-modifier setting 39→40 (7 gained / 6 lost, p=1.000).

### Compaction

`predict-files` compaction on top of plan-verify scores **28/87**, down from
42/87 (3 gained / 17 lost, **p=0.003**). This is the worst intervention in the
matrix.

## Full mini-code matrix

Sorted by resolved tasks. `errors` are task-level failures; the pass rate in
the CSV excludes them, so use `resolved/87` for comparison.

| # | Setting | Resolved | Errors | Mean s |
|---|---|---:|---:|---:|
| 03 | `verify2 + strict` | **43/87** | 31 | 798 |
| 00 | `plan-verify` control | **42/87** | 31 | 835 |
| 09 | `verify2 + prompt-change + strict + todos + nudge` | 40/87 | 36 | 856 |
| 13 | `plan-verify + nudge` | 40/87 | 32 | 824 |
| 07 | `verify2 + prompt-change + strict` | 39/87 | 30 | 805 |
| 08 | `verify2 + prompt-change + strict + todos` | 39/87 | 33 | 825 |
| 04 | `verify2 + todos` | 37/87 | 36 | 892 |
| 02 | `plan-verify + strict` | 35/87 | 39 | 895 |
| 06 | `verify2 + prompt-change` | 35/87 | 33 | 859 |
| 11 | `plan-verify + prompt-change + strict` | 35/87 | 37 | 880 |
| 12 | `plan-verify + strict + todos` | 34/87 | 33 | 862 |
| 01 | `verify2` | 32/87 | 33 | 920 |
| 05 | `verify2 + strict + todos` | 32/87 | 38 | 878 |
| 10 | `plan-verify + prompt-change` | 32/87 | 37 | 941 |
| 14 | `predict-files + plan-verify` | 28/87 | 40 | 880 |

### Factorial view

`PV` = `plan-verify`, `V2` = `plan-verify2`. `pc` = `prompt-change`.
Every row is a single seed.

| Run | Strategy | Strict | Todos | pc | Nudge | Compaction | Score |
|---|---|---|---|---|---|---|---:|
| 00 | PV | no | no | no | no | summarise | 42 |
| 01 | V2 | no | no | no | no | summarise | 32 |
| 02 | PV | yes | no | no | no | summarise | 35 |
| 03 | V2 | yes | no | no | no | summarise | **43** |
| 04 | V2 | no | yes | no | no | summarise | 37 |
| 05 | V2 | yes | yes | no | no | summarise | 32 |
| 06 | V2 | no | no | yes | no | summarise | 35 |
| 07 | V2 | yes | no | yes | no | summarise | 39 |
| 08 | V2 | yes | yes | yes | no | summarise | 39 |
| 09 | V2 | yes | yes | yes | yes | summarise | 40 |
| 10 | PV | no | no | yes | no | summarise | 32 |
| 11 | PV | yes | no | yes | no | summarise | 35 |
| 12 | PV | yes | yes | no | no | summarise | 34 |
| 13 | PV | no | no | no | yes | summarise | 40 |
| 14 | PV | no | no | no | no | predict-files | 28 |

Coverage: **12 of 16** core cells of the 2⁴ strategy × strict × todos × pc
grid, and **14 of 32** once nudge is included. Run 14 is a compaction variant
of run 00, so it does not add a core-factor cell.

## Baselines and budget alignment

| Agent | Old run | Aligned run (32k/200k) | Change |
|---|---:|---:|---:|
| Pi | 38/87 (16k/131k) | **34/87** | −4 |
| Claude Code | 35/87 (16k) | **38/87** | +3 |
| OpenCode | 31/87 (~32k) | **36/87** | +5 |

The aligned budgets help Claude Code and OpenCode but not Pi. These are single
runs; none of the three changes is established as significant.

The best mini-code setting (43/87) beats the best aligned baseline (Claude,
38/87) by five tasks.

## What is robust, what is noise

| Comparison | Δ | Gained / lost | McNemar p |
|---|---:|---:|---:|
| plan-verify → verify2+strict | +1 | 10 / 9 | 1.000 |
| verify2 → verify2+strict | +11 | 17 / 6 | **0.035** |
| plan-verify → plan-verify+strict | −7 | 6 / 13 | 0.167 |
| verify2 → verify2+todos | +5 | 14 / 9 | 0.405 |
| verify2+strict → +todos | −11 | 5 / 16 | **0.027** |
| verify2 → verify2+prompt-change | +3 | 15 / 12 | 0.701 |
| verify2+strict → +prompt-change | −4 | 8 / 12 | 0.503 |
| verify2+strict+todos → +prompt-change | +7 | 14 / 7 | 0.189 |
| all-modifiers → +nudge | +1 | 7 / 6 | 1.000 |
| plan-verify → +nudge | −2 | 9 / 11 | 0.824 |
| plan-verify → +predict-files | −14 | 3 / 17 | **0.003** |

McNemar exact two-sided on discordant task pairs; no multiple-comparison
correction.

Robust signals:

- **strict verification helps verify2** (+11, p=0.035);
- **todos hurt verify2+strict** (−11, p=0.027);
- **predict-files compaction hurts plan-verify** (−14, p=0.003).

Not established:

- verify2+strict vs plan-verify (43 vs 42, p=1.000);
- prompt-change anywhere;
- nudge anywhere;
- the baseline budget changes.

## Missing cells for a complete story

The current matrix is enough to show the main interaction, but not enough to
attribute every effect. Priorities:

| Priority | Gap | Missing runs |
|---|---|---:|
| 1 | Complete the 2⁴ strategy × strict × todos × pc grid | 4 |
| 1 | Complete nudge × strategy × strict | 3 |
| 2 | Attribute the old-vs-new gain to reply/context budgets | 3 |
| 3 | Compare the other planning strategies | 4 |
| 4 | Compaction, recovery levels and nudge limits | 5 |
| 5 | Three-seed replication (prepared separately) | 16 new |

### 1. Complete the 2⁴ grid — 4 runs

| Missing cell | Why |
|---|---|
| `plan-verify + todos` | Completes todos × strategy × strict; we only have the strict side for plan-verify. |
| `plan-verify + todos + prompt-change` | Completes todos × pc for plan-verify. |
| `plan-verify + strict + todos + prompt-change` | The plan-verify counterpart of run 08. |
| `verify2 + todos + prompt-change` | Completes todos × pc for verify2. |

With these four, every strategy × strict × todos × prompt-change combination is
measured once.

### 2. Complete nudge × strategy × strict — 3 runs

`plan-verify + nudge` exists (13). Missing:

| Missing cell | Why |
|---|---|
| **`verify2 + strict + nudge`** | The top follow-up: the only modifier not tested on the best cell. |
| `verify2 + nudge` | Completes the verify2 nudge side. |
| `plan-verify + strict + nudge` | Completes the plan-verify strict nudge side. |

The all-modifier + nudge cell (09) exists but cannot separate the nudge effect
from todos + prompt-change.

### 3. Budget attribution — 3 runs

The old control (36/87) used 8k/131k and the new control (42/87) uses 32k/200k,
but many other things changed too. A clean 2×2 on the same CLI needs:

| Reply \ Context | 131k | 200k |
|---|---:|---:|
| 8k | **missing** | **missing** |
| 32k | **missing** | existing (00/03) |

Run the three missing cells on `plan-verify` (or on `verify2 + strict` if the
goal is to maximise the best setting). Optional upside checks: 64k reply and
262k context on `verify2 + strict`.

### 4. Planning-strategy completeness — 4 runs

The matrix compares only `plan-verify` and `plan-verify2`. Missing:

- `plan-verify-step` (the old default) with and without strict — 2 runs;
- `open-plan` with and without strict — 2 runs.

`open-plan + strict` is a genuinely different path: the loop does not author the
plan, but strict verification adds a post-work check. Without strict, open-plan
has no completion check at all.

### 5. Compaction, recovery and nudge levels — 5 runs

- `plan-verify + predict-messages` — completes the compaction strategy set.
- `verify2 + predict-files` — was compaction harmful only on plan-verify?
- `verify2 + strict + prompt-change-plan` — the third runtime strategy.
- `verify2 + strict + nudge-limit 2` and `3` — only limit 1 has been tested.

### 6. Replication — 16 new runs, already prepared

See [`README_EXPERIMENT_REPLICAS.md`](README_EXPERIMENT_REPLICAS.md). Seed 1 is
the existing run; two new seeds per setting.

### Minimal complete story

If you only run seven more single-seed cells, run the four from priority 1 and
the three from priority 2. That completes the core 2⁴ grid and the nudge
2×2, and tells you whether `verify2 + strict + nudge` beats 43.

The four 2⁴-completion runs and the three budget cells are prepared as
**complete_ablations_1** and **complete_ablations_2**; see
[`README_EXPERIMENT_COMPLETE_ABLATIONS.md`](README_EXPERIMENT_COMPLETE_ABLATIONS.md).
They are not submitted while the cluster is down.

## Replication update (3 seeds)

The 3-seed replication is in
[`README_EXPERIMENT_REPLICAS.md`](README_EXPERIMENT_REPLICAS.md). The headline
means are:

| Setting | 3-seed mean | SD |
|---|---:|---:|
| verify2 + strict | **37.7** | 4.7 |
| plan-verify + nudge | 37.3 | 2.5 |
| plan-verify | 37.0 | 4.4 |
| Claude Code | 37.0 | 1.0 |
| verify2 | 36.0 | 6.1 |
| plan-verify + strict | 35.7 | 2.1 |
| Pi | 35.0 | 1.0 |

The top settings are within ~2 tasks and overlap heavily. The single-seed 43/87
scores were favorable seeds; `verify2` alone varies by 11 tasks across seeds
(32 / 43 / 33) and its 43 used fewer turns, tokens and timeouts than its low
seeds. OpenCode runs 2–3 are invalid: they are container memory-limit kills at
the 1.9 GB task profile, not model results. See the replication doc for details.

## Recommendations

1. Use **`plan-verify2 + --strict-verify`** as the default general setting.
2. Keep plain **`plan-verify`** as the lean fallback; it is statistically tied
   with the best setting and uses fewer meta-tokens.
3. Do **not** add dynamic todos to `verify2 + strict`.
4. Retest before trusting small deltas:
   - rerun `verify2 + strict` and `plan-verify` with different seeds;
   - test `verify2 + strict + nudge` (the only untested modifier on the best
     cell);
   - ablate output budget (16k / 32k / 64k) and context (131k / 200k) on
     `verify2 + strict`.

## Reproducibility

- Runs: `results/tb21-settings-*` and `results/tb21-baseline-*`.
- Configs: `experiments/settings-runs/`.
- Launcher: `experiments/slurm/mini-settings-run.sh`.
- Presets: `benchmarks/agents/mini_code.py`.
- Branch: `feat/benchmarking`, 0.3.0.0 CLI. The later urllib-only transport
  change landed after these runs and is not expected to change model behaviour.
