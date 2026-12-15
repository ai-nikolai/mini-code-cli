# Benchmark experiments: settings, names and results

This is the map for the Terminal-Bench 2.1 / SWE-bench setting matrix in
`benchmarks/agents/mini_code.py` and `experiments/settings-runs/`. It explains
what each `swe-*` preset means and what the current runs scored. The full
effect sizes, task-flip counts and significance tests are in
**[`README_EXPERIMENT_ABLATIONS.md`](README_EXPERIMENT_ABLATIONS.md)**.

The post-upgrade run order — TB seeds, then SWE-bench Lite SIFs/runs, then the
extra ablations, then the minimal multi-model set — is in
**[`README_RUN_PLAN.md`](README_RUN_PLAN.md)**. The multi-model details are in
**[`README_EXPERIMENT_MULTIMODEL.md`](README_EXPERIMENT_MULTIMODEL.md)**.
Token accounting (agent-reported vs uniform vLLM totals) is explained in
**[`README_TOKEN_COUNTS.md`](README_TOKEN_COUNTS.md)**. The token/request vs
score Pareto plots are in
**[`README_EXPERIMENT_PARETO.md`](README_EXPERIMENT_PARETO.md)**.

## Bottom line

- The shared CLI/harness fixes lifted the old plan-verify control from **36/87**
  to **42/87**; that gain is not caused by the planning knob.
- `plan-verify2 + strict` is the best setting: **43/87**. It edges out plain
  `plan-verify` (**42/87**) and confirms that verify2 is slightly better in
  general — but only with strict verification, not on its own.
- `plan-verify2` alone is **32/87**; `plan-verify + strict` is **35/87**, so
  strict is not a universal win. The useful interaction is
  **verify2 + strict**.
- `dynamic-todo-tracking` is inconsistent: it helps verify2 alone
  (**37/87** vs 32), but costs a lot on top of verify2+strict
  (**32/87** vs 43).
- `runtime-strategy prompt-change` does not beat the best setting:
  **35/87** on verify2, **39/87** on verify2+strict, **32–35/87** on
  plan-verify variants.
- `--allow-nudge` gives **40/87** on both plan-verify and the all-modifier
  setting, but still trails verify2+strict.
- The aligned baselines score **Claude 38/87**, **OpenCode 36/87**,
  **Pi 34/87**.
- For general use, prefer **`plan-verify2` + `--strict-verify`**. Keep plain
  `plan-verify` as the lean fallback when the native task timeout is tight.

## Naming scheme

```text
swe-...        a Terminal-Bench 2.1 / SWE-bench preset (auto-mode, shell, sudo)
...-plan-verify       the original plan + review strategy
...-plan-verify2      the machine-readable STATUS: DONE/INCOMPLETE strategy
...-strict            evidence-based strict verification
...-todos             dynamic todo tracking
...-prompt-change     runtime recovery strategy prompt-change
...-nudge             allow one truncated-reply nudge
...-predict-files     compaction strategy predict-files
...-predict-messages  compaction strategy predict-messages
```

All `swe-*` presets also set: 200,000 max context tokens, 600 s tool timeout,
600 s LLM timeout, 32,768 max reply tokens, temperature 0.6.

## Mini-code presets

| Name | Longer name | Flags / behaviour |
|---|---|---|
| `default` | bare agent | no shell, no plan, no sub-agents |
| `auto-shell` | unattended shell | `--auto-mode --enable-shell --sudo` |
| `plan` | plan mode | `--auto-mode --plan` |
| `subagents` | sub-agent delegation | `--auto-mode --enable-subagents` |
| `skills` | reusable skills | `--auto-mode --skills` |
| `long-context` | late compaction | `--auto-mode --max-context-tokens 131072` |
| `short-tool-timeout` | fail fast on hung commands | `--auto-mode --tool-timeout 30` |
| `all` | kitchen-sink features | auto-mode, shell, sudo, plan, sub-agents |
| `swe` | benchmark base | auto-mode, shell, sudo, 200k context, 32k reply, 600 s timeouts, temp 0.6 |
| `swe-plan` | plan-verify-step | `swe` + `--plan --plan-strategy plan-verify-step` |
| `swe-plan-verify` | plan + review | `swe` + `--plan --plan-strategy plan-verify` |
| `swe-plan-verify-strict` | plan + review + strict | `swe-plan-verify` + `--strict-verify` |
| `swe-plan-verify-nudge` | plan + review + nudge | `swe-plan-verify` + `--allow-nudge --nudge-limit 1` |
| `swe-plan-verify-prompt-change` | plan + review + recovery | `swe-plan-verify` + `--runtime-strategy prompt-change` |
| `swe-plan-verify-prompt-change-strict` | plan + review + recovery + strict | previous + `--strict-verify` |
| `swe-plan-verify-strict-todos` | plan + review + strict + todos | `swe-plan-verify-strict` + `--dynamic-todo-tracking` |
| `swe-plan-verify-todos` | plan + review + todos | `swe-plan-verify` + `--dynamic-todo-tracking` |
| `swe-plan-verify-todos-prompt-change` | plan + review + todos + recovery | `swe-plan-verify-todos` + `--runtime-strategy prompt-change` |
| `swe-plan-verify-strict-todos-prompt-change` | plan + review + strict + todos + recovery | `swe-plan-verify-strict-todos` + `--runtime-strategy prompt-change` |
| `swe-plan-verify2-todos-prompt-change` | verify2 + todos + recovery | `swe-plan-verify2-todos` + `--runtime-strategy prompt-change` |
| `swe-plan-verify-8k-200k` | plan-verify, 8k reply / 200k context | `swe-plan-verify` with `max_tokens=8192`, `max_context_tokens=200000` |
| `swe-plan-verify-32k-131k` | plan-verify, 32k reply / 131k context | `swe-plan-verify` with `max_tokens=32768`, `max_context_tokens=131072` |
| `swe-plan-verify-8k-131k` | plan-verify, 8k reply / 131k context | `swe-plan-verify` with `max_tokens=8192`, `max_context_tokens=131072` |
| `swe-plan-verify2` | plan + STATUS verdict | `swe` + `--plan --plan-strategy plan-verify2` |
| `swe-plan-verify2-strict` | verify2 + strict | `swe-plan-verify2` + `--strict-verify` |
| `swe-plan-verify2-strict-prompt-cut` | verify2 + strict + prompt budget | `swe-plan-verify2-strict` + `--prompt-cut-tokens 32000 --verify-context-tokens 12000` |
| `swe-plan-verify2-strict-grounded` | verify2 + strict + grounded verification | `swe-plan-verify2-strict` + `--grounded-verify` |
| `swe-plan-verify2-strict-cut-grounded` | prompt budget + grounded verification | `swe-plan-verify2-strict` + prompt budget + `--grounded-verify` |
| `swe-plan-verify2-todos` | verify2 + todos | `swe-plan-verify2` + `--dynamic-todo-tracking` |
| `swe-plan-verify2-strict-todos` | verify2 + strict + todos | `swe-plan-verify2-strict` + `--dynamic-todo-tracking` |
| `swe-plan-verify2-prompt-change` | verify2 + recovery | `swe-plan-verify2` + `--runtime-strategy prompt-change` |
| `swe-plan-verify2-prompt-change-strict` | verify2 + recovery + strict | `swe-plan-verify2-prompt-change` + `--strict-verify` |
| `swe-plan-verify2-prompt-change-strict-todos` | all verify2 modifiers | `swe-plan-verify2-prompt-change-strict` + `--dynamic-todo-tracking` |
| `swe-plan-verify2-prompt-change-strict-todos-nudge` | all + nudge | previous + `--allow-nudge --nudge-limit 1` |
| `swe-open-plan` | agent-owned plan file | `swe` + `--plan --plan-strategy open-plan` |
| `swe-compaction-predict-files` | predict-files compaction | `swe` + `--compaction-strategy predict-files` |
| `swe-compaction-predict-messages` | predict-messages compaction | `swe` + `--compaction-strategy predict-messages` |
| `swe-compaction-predict-files-plan-verify` | predict-files + plan-verify | `swe-plan-verify` + `--compaction-strategy predict-files` |
| `swe-background` | background tasks | `swe` + `--background` |

## Planning strategies

| Strategy | Meaning |
|---|---|
| `plan-verify` | Author a plan, review it when the work settles, and keep the post-review step only if it calls a tool. Lean and cheap. |
| `plan-verify2` | Author a plan, then ask for one machine-readable verdict (`STATUS: DONE` / `INCOMPLETE` / `IN PROGRESS`). `DONE` ends the turn; unfinished work is re-queued. More explicit, but more turns. |
| `plan-verify-step` | The original: always run one post-review step and keep it. |
| `open-plan` | The agent owns `PLAN.md` and edits it with the normal file tools; no loop-authored plan. |

## Current run matrix (Terminal-Bench 2.1, 87 tasks)

All rows are complete unless marked otherwise.

| # | Config | Setting | Score | Errors |
|---|---|---|---:|---:|
| **03** | **`verify2-strict`** | **`swe-plan-verify2-strict`** | **43/87** | 31 |
| 00 | `plan-verify-control` | `swe-plan-verify` | **42/87** | 31 |
| 09 | `verify2-prompt-change-strict-todos-nudge` | `...-nudge` | **40/87** | 36 |
| 13 | `verify-nudge` | `swe-plan-verify-nudge` | **40/87** | 32 |
| 07 | `verify2-prompt-change-strict` | `swe-plan-verify2-prompt-change-strict` | **39/87** | 30 |
| 08 | `verify2-prompt-change-strict-todos` | `swe-plan-verify2-prompt-change-strict-todos` | **39/87** | 33 |
| 04 | `verify2-todos` | `swe-plan-verify2-todos` | **37/87** | 36 |
| 02 | `verify-strict` | `swe-plan-verify-strict` | **35/87** | 39 |
| 06 | `verify2-prompt-change` | `swe-plan-verify2-prompt-change` | **35/87** | 33 |
| 11 | `verify-prompt-change-strict` | `swe-plan-verify-prompt-change-strict` | **35/87** | 37 |
| 12 | `verify-strict-todos` | `swe-plan-verify-strict-todos` | **34/87** | 33 |
| 01 | `verify2` | `swe-plan-verify2` | **32/87** | 33 |
| 05 | `verify2-strict-todos` | `swe-plan-verify2-strict-todos` | **32/87** | 38 |
| 10 | `verify-prompt-change` | `swe-plan-verify-prompt-change` | **32/87** | 37 |
| 14 | `compaction-plan-verify` | `swe-compaction-predict-files-plan-verify` | **28/87** | 40 |

### Baselines

| Agent | Setting | Old run | Aligned run (32k/200k) |
|---|---|---:|---:|
| Pi | `all-tools` | 38/87 (16k/131k) | **34/87** |
| Claude Code | `bypass-permissions` | 35/87 (16k) | **38/87** |
| OpenCode | `default` | 31/87 (~32k) | **36/87** |

### Reading the result

- `verify2 + strict` is the best measured setting at **43/87**.
- `plan-verify` control is a close second at **42/87**.
- The nudge variants reach **40/87**, but do not beat verify2+strict.
- `dynamic todos` and `prompt-change` do not improve the best setting; their
  effects depend strongly on which strategy they are combined with.
- The compaction combination is the worst cell (**28/87**).
- With aligned budgets, Claude Code (**38**) and OpenCode (**36**) improve;
  Pi drops from 38 to 34.

## Response budgets (fairness note)

| Agent | Reply budget | Context | Completed run used | Follow-up runs |
|---|---:|---:|---|---|
| mini-code | **32,768** | 200,000 | 32k / 200k | same |
| Pi | **32,768** | 200,000 | **16,384 / 131,072** (Pi defaults) | 32k / 200k |
| OpenCode | **~32,000** (OpenCode caps at 32k) | 200,000 | ~32k / server default | 32k / 200k |
| Claude Code | **32,768** | 200,000 | **16,384 / 200k** | 32k / 200k |

So the completed Pi baseline was run with **half** mini-code's reply budget and a
smaller context, and the completed Claude baseline used 16k. The follow-up
baseline reruns (`pi2`, `claude2`, `opencode2`) use the same 32k reply and 200k
context as mini-code. Claude now sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS=200000`
and `CLAUDE_CODE_MAX_OUTPUT_TOKENS=32768`; its completed run still used 16k, so
quote the old and new budgets separately.

## What the follow-ups showed

The follow-up matrix is complete:

| Follow-up | Score | Verdict |
|---|---:|---|
| `plan-verify + strict` | 35/87 | strict does **not** help the lean strategy |
| `verify2 + prompt-change` | 35/87 | recovery alone is worse than verify2+strict |
| `verify2 + prompt-change + strict` | 39/87 | still below 43 |
| `plan-verify + prompt-change` | 32/87 | worse than control |
| `plan-verify + prompt-change + strict` | 35/87 | worse than control |
| `plan-verify + nudge` | 40/87 | nudge helps, but not enough |
| all modifiers + nudge | 40/87 | +1 over the same cell without nudge |
| `plan-verify + strict + todos` | 34/87 | todos hurt again |
| `predict-files + plan-verify` | 28/87 | compaction is the wrong lever here |

If we keep going, the clean next experiments are:

1. **`verify2 + strict + nudge`** — the nudge is the only modifier that came
   close to the best cell and has not been tested on it.
2. **Rerun `verify2 + strict` and `plan-verify`** — 43 vs 42 is one task; a
   second seed would tell us whether the ordering is real.
3. **Output-budget ablation** — 16k vs 32k vs 64k on `verify2 + strict`, now
   that the baseline harness pins 32k.
4. **Context-budget ablation** — 131k vs 200k on the same setting.

The 3-seed replication study (8 settings, existing run + 2 new runs each) is
prepared in **[`README_EXPERIMENT_REPLICAS.md`](README_EXPERIMENT_REPLICAS.md)**.
It is not submitted while the cluster is down.

The full SWE-bench Lite campaign (300 instances, four agents) is prepared in
**[`README_EXPERIMENT_SWE_LITE.md`](README_EXPERIMENT_SWE_LITE.md)**. It uses
node-local scratch so the 1 TB home quota is not at risk.

## Stdlib-only HTTP

The last third-party dependency has been removed. `mini_code_cli/utils.py` now
uses the `urllib` shim unconditionally, and `pyproject.toml` declares no runtime
dependencies. The shim keeps the small requests-compatible surface the module
uses (`get`, `post`, `exceptions.RequestException`, `status_code`, `text`,
`json()`, `raise_for_status()`), so mini-code installs and runs with only the
standard library.
