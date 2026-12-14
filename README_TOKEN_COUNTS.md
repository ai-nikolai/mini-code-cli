# Token accounting

Every benchmark run now records token use at three levels. Use the **vLLM**
columns for comparisons across agents; the agent-reported columns are useful
per-task detail but are not complete.

## 1. Per-task `metrics.csv` (agent-reported)

Each task row has `prompt_tokens`, `completion_tokens`, `total_tokens`,
`llm_calls` and `tool_calls` when the agent's log reports them.

Coverage is agent-dependent:

| Agent | Completed TB task rows with tokens |
|---|---:|
| Claude Code | 348 / 348 (100%) |
| Pi | 348 / 348 (100%) |
| OpenCode | 278 / 348 (~80%) |
| mini-code | 1,364 / 2,175 (~63%) |

Timed-out or killed tasks often never print the closing usage banner, so the
per-task token cells stay empty rather than being guessed.

## 2. Per-trial `manifest.json` (`token_usage`, vLLM server)

The runner scrapes vLLM's `/metrics` before and after each trial and stores the
deltas:

```json
{
  "prompt_tokens_delta": 48948205,
  "generation_tokens_delta": 2251284,
  "requests_delta": 1167
}
```

This is agent-neutral and covers every request the server handled, including
timed-out tasks. All completed single-job TB runs and baselines have these totals. Remote API
endpoints do not expose the counters, so they stay empty for those runs.

One caveat: run `03 verify2 + strict` was OOM-killed and resumed. The final
manifest only has the vLLM delta for the 16 tasks the resumed job ran, not the
first 71; its `vllm_*` columns are therefore blank in the campaign summary
rather than being silently divided by 87. All other current TB runs cover the
whole 87-task trial.

## 3. Campaign `summary_results.csv`

Added columns (appended after the existing columns, never reordered):

| Column | Meaning |
|---|---|
| `vllm_prompt_tokens` | Total prompt tokens across the trial(s) |
| `vllm_generation_tokens` | Total generated tokens |
| `vllm_total_tokens` | Prompt + generation |
| `vllm_requests` | Successful vLLM requests |
| `mean_vllm_prompt_tokens` | Prompt tokens per trial (all tasks) |
| `mean_vllm_generation_tokens` | Generation tokens per trial (all tasks) |
| `mean_vllm_tokens` | Total tokens per trial (all tasks) — **use this for cross-agent comparison** |

The older columns remain:

| Column | Meaning |
|---|---|
| `mean_tokens` | Mean of agent-reported per-task totals (only tasks that reported) |
| `mean_prompt_tokens` / `mean_completion_tokens` | Same agent-reported subset |
| `mean_llm_calls` / `mean_tool_calls` / `mean_turns` | Agent-reported, may be empty for Claude/Pi |

So, for example, the `verify2 + strict` run has:

```text
mean_tokens (agent-reported subset)   2,016,103
mean_vllm_tokens (all 87 tasks)         588,500
vllm_total_tokens                     51,199,489
```

These are different measures: the first is a per-task average over reported
tasks; the second is the server's total divided by all trials.

## Backfill and future runs

The existing campaign summaries were backfilled from their manifests, so every
completed TB run now has both old and new columns (except the partial run 03
vLLM fields noted above). Old SWE smoke runs predate the vLLM metrics path and
remain empty; the pending phase-2b SWE runs and the multi-model jobs will
populate these columns when they finish.

## How to read token counts

- **Compare agents/models** with `mean_vllm_tokens` (and the `vllm_*` totals).
- **Inspect per-task behaviour** with `metrics.csv`; remember missing cells are
  timeouts or missing banners, not zero.
- A task timeout still has a model cost: it appears in the vLLM totals, not in
  the agent-reported subset.
