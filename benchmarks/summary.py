"""``summary_results.csv``: one row per (dataset, agent, mode).

The suites already write a per-run CSV (:mod:`benchmarks.results`); this module
turns a *campaign* -- several runs, one per agent, all under one results
directory -- into the single file a person opens first:

    results/<dataset>-<agent>-<mode>-<timestamp>/summary_results.csv

The columns are fixed, because this file is the deliverable of a benchmark run and
scripts read it (``dataset,agent,mode,trials,resolved,pass_rate,mean_reward,
mean_seconds,mean_tokens,run_id,status``). Anything the harness cannot measure is
left empty rather than guessed: an empty ``mean_tokens`` means "this suite does not
report tokens", not zero.
"""
import csv
import json
import os

#: Column order of ``summary_results.csv`` -- part of the interface, do not reorder.
#: ``errors``/``timeouts`` are appended so the comparable ``pass_rate`` is not
#: the only place a harness failure is visible.
SUMMARY_COLUMNS = (
    "dataset", "agent", "mode", "trials", "resolved", "pass_rate",
    "mean_reward", "mean_seconds", "mean_tokens", "run_id", "status",
    "errors", "timeouts", "mean_prompt_tokens", "mean_completion_tokens",
    "mean_llm_calls", "mean_tool_calls", "mean_turns", "mean_cost_usd",
    "tool_names",
    # Agent-neutral totals scraped from vLLM's /metrics for the whole trial.
    # Unlike mean_tokens (agent-reported and missing on some timeouts), these
    # cover every request the server handled.
    "vllm_prompt_tokens", "vllm_generation_tokens", "vllm_total_tokens",
    "vllm_requests", "mean_vllm_prompt_tokens", "mean_vllm_generation_tokens",
    "mean_vllm_tokens",
)


def _sum_token_usage(token_usage):
    """Sum manifest ``token_usage`` records (one dict per trial)."""
    if not token_usage:
        return None
    records = token_usage if isinstance(token_usage, list) else [token_usage]
    prompt = generation = requests = 0
    found = False
    for record in records:
        if not isinstance(record, dict):
            continue
        if (record.get("prompt_tokens_delta") is None
                and record.get("generation_tokens_delta") is None):
            continue
        found = True
        prompt += int(record.get("prompt_tokens_delta") or 0)
        generation += int(record.get("generation_tokens_delta") or 0)
        requests += int(record.get("requests_delta") or 0)
    if not found:
        return None
    return prompt, generation, requests


def vllm_token_columns(token_usage, trials):
    """Uniform server-side token columns for one summary row."""
    totals = _sum_token_usage(token_usage)
    if totals is None:
        return {
            "vllm_prompt_tokens": None,
            "vllm_generation_tokens": None,
            "vllm_total_tokens": None,
            "vllm_requests": None,
            "mean_vllm_prompt_tokens": None,
            "mean_vllm_generation_tokens": None,
            "mean_vllm_tokens": None,
        }
    prompt, generation, requests = totals
    total = prompt + generation
    per_trial = (lambda value: round(value / trials, 4)
                 if trials else None)
    return {
        "vllm_prompt_tokens": prompt,
        "vllm_generation_tokens": generation,
        "vllm_total_tokens": total,
        "vllm_requests": requests,
        "mean_vllm_prompt_tokens": per_trial(prompt),
        "mean_vllm_generation_tokens": per_trial(generation),
        "mean_vllm_tokens": per_trial(total),
    }

#: Filename written into the campaign directory.
SUMMARY_FILENAME = "summary_results.csv"


def _mean(values):
    """Mean of the numbers present, or ``None`` so the cell stays empty."""
    numbers = [float(v) for v in values if v is not None]
    if not numbers:
        return None
    return round(sum(numbers) / len(numbers), 4)


def _rewards(outcomes):
    """Per-trial reward, from whichever shape the suite recorded.

    Terminal-Bench reports ``{"verifier_result": {"rewards": {...}}}`` and the
    suite keeps that mapping under ``extra["rewards"]``; a task resolved only when
    the best metric reaches 1.0. SWE-bench is binary, so its resolved flag is the
    reward -- using the same column for both keeps one CSV readable.
    """
    values = []
    for outcome in outcomes:
        # Harness errors/timeouts are not rewards; including them as 0.0 would
        # put infrastructure noise into the mean reward.
        if outcome.outcome in ("error", "timeout"):
            continue
        extra = getattr(outcome, "extra", None) or {}
        rewards = extra.get("rewards") if isinstance(extra, dict) else None
        if rewards:
            values.append(max(float(v) for v in rewards.values()))
        else:
            values.append(1.0 if outcome.resolved else 0.0)
    return values


def _tokens(outcomes):
    """Per-trial token totals, when the agent reported them."""
    from .metrics import outcome_metrics

    values = []
    for outcome in outcomes:
        tokens = outcome_metrics(outcome).get("total_tokens")
        if tokens is None:
            extra = getattr(outcome, "extra", None) or {}
            if isinstance(extra, dict):
                tokens = extra.get("tokens") or extra.get("total_tokens")
                if tokens is None and ("input_tokens" in extra
                                       or "output_tokens" in extra):
                    tokens = (int(extra.get("input_tokens") or 0)
                              + int(extra.get("output_tokens") or 0))
        if isinstance(tokens, (int, float)):
            values.append(tokens)
    return values


def _metric_mean(outcomes, key):
    from .metrics import outcome_metrics

    values = []
    for outcome in outcomes:
        value = outcome_metrics(outcome).get(key)
        if isinstance(value, (int, float)):
            values.append(value)
    return _mean(values)


def row_for(dataset, agent, mode, run_id, outcomes, status="ok",
            token_usage=None):
    """Build one summary row from a run's outcomes.

    ``pass_rate`` is ``resolved / (resolved + unresolved)``: a harness error or
    timeout is reported in its own column and does not become a wrong answer.
    ``status`` still reflects the raw outcome mix, so a cell with errors can
    never look as clean as one without.
    """
    from .metrics import outcome_metrics

    trials = len(outcomes)
    resolved = sum(1 for o in outcomes if o.resolved)
    errors = sum(1 for o in outcomes if o.outcome == "error")
    timeouts = sum(1 for o in outcomes if o.outcome == "timeout")
    comparable = trials - errors - timeouts
    if status == "ok":
        if trials == 0:
            status = "no_results"
        elif resolved == 0 and (errors or timeouts) == trials:
            status = "all_failed"
        elif errors or timeouts:
            status = "partial_failures"
    return {
        "dataset": dataset,
        "agent": agent,
        "mode": mode,
        "trials": trials,
        "resolved": resolved,
        "pass_rate": (round(resolved / comparable, 4) if comparable else None),
        "mean_reward": _mean(_rewards(outcomes)),
        "mean_seconds": _mean([o.duration_seconds for o in outcomes]),
        "mean_tokens": _mean(_tokens(outcomes)),
        "run_id": run_id,
        "status": status,
        "errors": errors,
        "timeouts": timeouts,
        "mean_prompt_tokens": _metric_mean(outcomes, "prompt_tokens"),
        "mean_completion_tokens": _metric_mean(outcomes, "completion_tokens"),
        "mean_llm_calls": _metric_mean(outcomes, "llm_calls"),
        "mean_tool_calls": _metric_mean(outcomes, "tool_calls"),
        "mean_turns": _metric_mean(outcomes, "turns"),
        "mean_cost_usd": _metric_mean(outcomes, "cost_usd"),
        "tool_names": ";".join(sorted({
            name for outcome in outcomes
            for name in (outcome_metrics(outcome).get("tool_names") or [])})),
        **vllm_token_columns(token_usage, trials),
    }


def read_vllm_token_usage(run_dir):
    """Read per-trial vLLM token deltas from a run's manifest."""
    manifest_path = os.path.join(run_dir, "manifest.json")
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return None
    usages = [trial.get("token_usage") for trial in manifest.get("trials", [])
              if isinstance(trial, dict) and trial.get("token_usage")]
    return usages or None


def write_summary(results_dir, rows, filename=SUMMARY_FILENAME):
    """Write ``summary_results.csv`` into ``results_dir``; return its path."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else row.get(key))
                             for key in SUMMARY_COLUMNS})
    return path


def read_run_outcomes(run_dir):
    """Outcomes of one ``python -m benchmarks run`` directory.

    ``results.jsonl`` is the machine-readable record; a run that died before
    writing it still counts (as a row with zero trials), because a missing agent in
    a comparison is exactly what the summary must not hide.
    """
    from .results import read_results

    # A campaign runs *inside* the directory it hands the runner, so the file sits
    # at <campaign>/<agent>/<run-id>/<trial>/results.jsonl -- one per trial, not
    # one per agent. Reading only <agent>/results.jsonl silently reported every
    # agent as "0 trials", which is the one number a summary must never get wrong.
    direct = os.path.join(run_dir, "results.jsonl")
    if os.path.isfile(direct):
        return read_results(direct)
    outcomes = []
    for root, dirs, files in os.walk(run_dir):
        # `_prepare` holds dataset inputs, not trial results; walking it (or a
        # stale nested campaign) must not add the same trial twice.
        dirs[:] = [name for name in dirs if name not in ("_prepare",)]
        if "results.jsonl" in files:
            outcomes.extend(read_results(os.path.join(root, "results.jsonl")))
    return outcomes


def run_metadata(run_dir):
    """``(run_id, manifest)`` for a run directory, tolerating a missing manifest."""
    manifest_path = os.path.join(run_dir, "manifest.json")
    run_id = os.path.basename(os.path.abspath(run_dir))
    if not os.path.isfile(manifest_path):
        return run_id, None
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return run_id, None
    return manifest.get("run_id") or run_id, manifest


__all__ = ["SUMMARY_COLUMNS", "SUMMARY_FILENAME", "read_run_outcomes",
           "read_vllm_token_usage", "row_for", "run_metadata",
           "vllm_token_columns", "write_summary"]
