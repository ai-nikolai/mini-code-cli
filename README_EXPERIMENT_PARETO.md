# Pareto plots: token and request cost vs score

Generated from the eight replicated settings (3 seeds each, except where noted).
Costs are the vLLM server totals from `manifest.json`; score is resolved tasks
out of 87.

![Tokens and requests vs score](docs/assets/experiment_pareto.png)

Individual panels:

- [Tokens vs score](docs/assets/experiment_pareto_tokens.png)
- [Requests vs score](docs/assets/experiment_pareto_requests.png)

## Data

Means over valid seeds. `verify2 + strict` uses seeds 2–3 for token/request
costs because seed 1 (run 03) only has the final 16-task resume segment.
OpenCode uses seed 1 only; seeds 2–3 are invalid memory-limit runs.

| Setting | Score | Tokens (M) | Requests |
|---|---:|---:|---:|
| Pi | 35.0 | 202.7 | 4,556 |
| OpenCode (n=1) | 36.0 | 289.5 | 4,866 |
| plan-verify | 37.0 | 300.1 | 6,245 |
| verify2 | 36.0 | 333.5 | 6,413 |
| verify2 + strict | 37.7 | 334.2 | 6,592 |
| plan-verify + strict | 35.7 | 340.0 | 6,642 |
| plan-verify + nudge | 37.3 | 346.3 | 7,053 |
| Claude Code | 37.0 | 505.5 | 5,582 |

## Pareto frontiers

Minimise cost, maximise score.

**Tokens vs score**

```text
Pi → OpenCode → plan-verify → verify2 + strict
```

**Requests vs score**

```text
Pi → OpenCode → Claude Code → verify2 + strict
```

What it says:

- **`verify2 + strict` is on both frontiers** and has the highest mean score.
  Its mean advantage over `plan-verify` is small (37.7 vs 37.0), and the error
  bars overlap heavily, so this is a cost/score trade-off, not a significant win.
- **Pi is the cheapest** on both axes but scores lower (35.0).
- **`plan-verify` is token-efficient** but drops off the request frontier:
  Claude Code reaches the same score (37.0) with about 11% fewer requests,
  while using far more prompt tokens.
- **OpenCode is on both frontiers only at n=1**; its two other seeds failed on
  memory limits, so treat its position as preliminary.
- `verify2`, `plan-verify + strict` and `plan-verify + nudge` are dominated on
  both axes by at least one other setting.

## Caveats

- The frontier is computed from **seed means**, not from a confidence region.
  Faint dots show individual seeds; the spread is large enough that several
  frontiers could swap in a new set of seeds.
- `verify2 + strict` token/request cost is based on seeds 2–3 only (see
  `README_TOKEN_COUNTS.md` for the partial run 03 token caveat).
- OpenCode has only one valid seed.
- Prompt tokens are cumulative across requests (every LLM call includes the
  conversation so far), so cost is not the same as unique-context size.

Reproduce with:

```bash
~/miniconda3/envs/env_vllm30/bin/python experiments/settings-runs/plot_pareto.py
```
