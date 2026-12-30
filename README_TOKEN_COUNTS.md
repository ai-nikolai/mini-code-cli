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

## Actual tokens of the final 3-seed runs

These are the vLLM server totals from each run's `manifest.json`. They are not
agent-reported subsets; they include every request the server handled.

### Per-setting means (valid seeds)

`Total/task` is the total divided by all 87 tasks.

| Setting | Seeds | Prompt | Generation | Total | Total/task | Requests |
|---|---:|---:|---:|---:|---:|---:|
| Pi | 3 | 197.3M | 5.3M | **202.7M** | 2.33M | 4,556 |
| plan-verify | 3 | 289.2M | 10.9M | **300.1M** | 3.45M | 6,245 |
| verify2 | 3 | 321.7M | 11.7M | **333.5M** | 3.83M | 6,413 |
| verify2 + strict | 2* | 322.6M | 11.6M | **334.2M** | 3.84M | 6,592 |
| plan-verify + strict | 3 | 328.7M | 11.3M | **340.0M** | 3.91M | 6,642 |
| plan-verify + nudge | 3 | 335.1M | 11.2M | **346.3M** | 3.98M | 7,053 |
| Claude Code | 3 | 496.7M | 8.8M | **505.5M** | 5.81M | 5,582 |
| OpenCode | 1* | 283.7M | 5.8M | **289.5M** | 3.33M | 4,866 |

`*` verify2 + strict seed 1 (run 03) is excluded from the mean because its
manifest only covers the final 16-task resume segment. `*` OpenCode seeds 2–3
are excluded from the score/token mean because those runs are invalid
(memory-limit kills); their token counters were still captured.

### Per-seed detail

| Setting | Seed | Resolved | Prompt | Generation | Total | Requests |
|---|---:|---:|---:|---:|---:|---:|
| verify2 + strict | 1* | 43 | 48,948,205 | 2,251,284 | 51,199,489 | 1,167 |
| verify2 + strict | 2 | 36 | 315,811,888 | 11,049,092 | 326,860,980 | 6,299 |
| verify2 + strict | 3 | 34 | 329,384,279 | 12,123,549 | 341,507,828 | 6,886 |
| plan-verify | 1 | 42 | 292,571,315 | 10,806,604 | 303,377,919 | 6,322 |
| plan-verify | 2 | 35 | 289,392,064 | 10,526,412 | 299,918,476 | 6,346 |
| plan-verify | 3 | 34 | 285,648,681 | 11,230,238 | 296,878,919 | 6,066 |
| verify2 | 1 | 32 | 305,346,575 | 11,613,157 | 316,959,732 | 6,232 |
| verify2 | 2 | 43 | 297,099,760 | 11,137,826 | 308,237,586 | 6,407 |
| verify2 | 3 | 33 | 362,776,327 | 12,455,507 | 375,231,834 | 6,601 |
| plan-verify + strict | 1 | 35 | 341,035,900 | 11,574,179 | 352,610,079 | 6,693 |
| plan-verify + strict | 2 | 34 | 346,729,755 | 11,202,394 | 357,932,149 | 6,777 |
| plan-verify + strict | 3 | 38 | 298,424,663 | 11,119,298 | 309,543,961 | 6,457 |
| plan-verify + nudge | 1 | 40 | 299,335,711 | 11,493,342 | 310,829,053 | 6,657 |
| plan-verify + nudge | 2 | 35 | 374,074,531 | 11,514,046 | 385,588,577 | 7,734 |
| plan-verify + nudge | 3 | 37 | 331,896,079 | 10,536,423 | 342,432,502 | 6,769 |
| Claude Code | 1 | 38 | 463,229,813 | 8,445,030 | 471,674,843 | 5,324 |
| Claude Code | 2 | 37 | 603,786,932 | 9,146,446 | 612,933,378 | 6,263 |
| Claude Code | 3 | 36 | 423,175,901 | 8,817,794 | 431,993,695 | 5,158 |
| OpenCode | 1 | 36 | 283,723,941 | 5,777,930 | 289,501,871 | 4,866 |
| OpenCode | 2† | 1 | 330,649,443 | 6,753,974 | 337,403,417 | 5,413 |
| OpenCode | 3† | 2 | 315,055,412 | 6,621,765 | 321,677,177 | 5,226 |
| Pi | 1 | 34 | 182,759,652 | 5,245,100 | 188,004,752 | 4,488 |
| Pi | 2 | 35 | 193,877,399 | 5,364,483 | 199,241,882 | 4,471 |
| Pi | 3 | 36 | 215,352,004 | 5,404,734 | 220,756,738 | 4,710 |

`*` partial 03 segment; `†` invalid OpenCode runs (memory kills).

## How to read token counts

- **Compare agents/models** with `mean_vllm_tokens` (and the `vllm_*` totals).
- **Inspect per-task behaviour** with `metrics.csv`; remember missing cells are
  timeouts or missing banners, not zero.
- A task timeout still has a model cost: it appears in the vLLM totals, not in
  the agent-reported subset.
