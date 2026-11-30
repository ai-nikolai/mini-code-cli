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
