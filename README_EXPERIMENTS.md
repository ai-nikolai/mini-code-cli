# Benchmark experiments: settings, names and results

This is the map for the Terminal-Bench 2.1 / SWE-bench setting matrix in
`benchmarks/agents/mini_code.py` and `experiments/settings-runs/`. It explains
what each `swe-*` preset means, what the current runs scored, and which
follow-ups are still missing.

## Bottom line

- The shared CLI/harness fixes lifted the old plan-verify control from **36/87**
  to **42/87**; that gain is not caused by the planning knob.
- `plan-verify2` alone is **not** better (**32/87**). `plan-verify2 + strict`
  is **slightly better in general**: 35/71 = 49.3% so far vs 42/87 = 48.3%
  for plan-verify, with ~41–42/87 projected.
- `dynamic-todo-tracking` costs turns and timeouts: `verify2+strict+todos` is
  **32/87**.
- `runtime-strategy prompt-change` recovers most of that loss:
  `verify2+strict+todos+prompt-change` is **39/87**.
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
| `swe-plan-verify2` | plan + STATUS verdict | `swe` + `--plan --plan-strategy plan-verify2` |
| `swe-plan-verify2-strict` | verify2 + strict | `swe-plan-verify2` + `--strict-verify` |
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

| # | Config | Setting | Score | Status |
|---|---|---|---:|---|
| 00 | `plan-verify-control` | `swe-plan-verify` | **42/87** | complete |
| 01 | `verify2` | `swe-plan-verify2` | **32/87** | complete |
| 02 | `verify-strict` | `swe-plan-verify-strict` | — | **not run** |
| 03 | `verify2-strict` | `swe-plan-verify2-strict` | **35/71** | partial; resume job `1744767` pending |
| 04 | `verify2-todos` | `swe-plan-verify2-todos` | — | **not run** |
| 05 | `verify2-strict-todos` | `swe-plan-verify2-strict-todos` | **32/87** | complete |
| 06 | `verify2-prompt-change` | `swe-plan-verify2-prompt-change` | — | **not run** |
| 07 | `verify2-prompt-change-strict` | `swe-plan-verify2-prompt-change-strict` | — | **not run** |
| 08 | `verify2-prompt-change-strict-todos` | `swe-plan-verify2-prompt-change-strict-todos` | **39/87** | complete |
| 09 | `verify2-prompt-change-strict-todos-nudge` | `...-nudge` | — | **not run** |

### Baselines

| Agent | Setting | Score | Note |
|---|---|---:|---|
| Pi | `all-tools` | **38/87** | completed with Pi's 16k/131k defaults |
| Claude Code | `bypass-permissions` | **35/87** | completed with a 16k cap |
| OpenCode | `default` | **31/87** | completed at ~32k |
| Pi `pi2` | `all-tools` | pending | 32k / 200k |
| Claude Code `claude2` | `bypass-permissions` | pending | 32k / 200k |
| OpenCode `opencode2` | `default` | pending | 32k / 200k |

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

## Follow-on runs from plan-verify

Priority order:

1. **`swe-plan-verify-strict`** (run 02) — the missing cell. Does strict
   verification help the lean strategy as much as it helped verify2?
2. **`swe-plan-verify2-prompt-change`** (06) and
   **`swe-plan-verify2-prompt-change-strict`** (07) — isolate prompt-change
   from the todos penalty.
3. Add **`swe-plan-verify-prompt-change`** and
   **`swe-plan-verify-prompt-change-strict`** — the same recovery switch on the
   lean strategy.
4. **`swe-plan-verify-nudge`** — under the new 32k budget, does the truncation
   nudge still matter?
5. **`swe-plan-verify-strict-todos`** — check whether todos hurt plan-verify as
   much as they hurt verify2.
6. **`swe-compaction-predict-files-plan-verify`** — retest the old best
   compaction combination under the new context budget.

If the goal is simply “beat 42/87”, the most promising next three are:
`plan-verify + strict`, `verify2 + strict + prompt-change`, and
`plan-verify + strict + prompt-change`.

## After the follow-up runs

The last third-party dependency is still `requests`: `mini_code_cli/utils.py`
prefers it when installed and `pyproject.toml` declares it, although the full
stdlib `urllib` shim is already there for bare task images. Once the runs above
are complete, make the shim the only HTTP path and drop `requests` from
`pyproject.toml`, so mini-code installs with no runtime dependencies.
