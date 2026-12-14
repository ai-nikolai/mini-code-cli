"""The one command a person runs: ``benchmarks/run_benchmarks.py``.

    python benchmarks/run_benchmarks.py --dataset swe-bench --agent mini-code --mode short_eval
    python benchmarks/run_benchmarks.py --dataset terminalbench-2.1 --agent all --mode short

It exists because the harness underneath has three moving parts -- a config, a
suite and an agent -- and "which config, which limit, which timeouts" is exactly
the knowledge that should not have to be retyped (or mis-remembered) per run.

What it does:

* picks the config for the dataset and applies the mode as an override (limit,
  concurrency, evaluation on/off, timeouts);
* expands ``--agent all`` into one run per agent, all under one campaign directory;
* runs each agent's matrix, then writes ``results/<campaign>/summary_results.csv``
  with one row per agent (:mod:`benchmarks.summary`);
* ``--dry-run`` prints the commands that would run and the summary path, without
  touching a container or the model server.

Modes are deliberately few. ``short`` is a smoke run whose purpose is "does this
agent work end to end", so graders are off and it is cheap to repeat;
``short_eval`` is the same size with the graders on, so the number it prints is a
real score; ``full`` drops the limit and gives agents an hour.
"""
import argparse
import datetime
import os
import sys

from . import metrics as metrics_module
from . import summary as summary_module
from .cli import _cmd_prepare, _reuse_prepared_inputs
from .config import ConfigError, load_config, parse_config, validate_config
from .runner import Runner

EXIT_OK = 0
EXIT_PROBLEM = 2

#: ``--dataset`` -> (config file, suite name, label used in the CSV[, overrides]).
#:
#: The optional fourth item is applied to the suite's own keys, which is how
#: ``swe-bench-lite`` reuses the same config, models and agents: Lite is the same
#: harness, the same ``swebench`` package and the same published instance images
#: (``swebench/sweb.eval.x86_64.*``), only a different HuggingFace dataset --
#: 300 instances instead of 500. Nothing else has to exist for it.
#: Five SWE-bench Lite instances that are *not* the five Verified runs use
#: (astropy__astropy-12907/13033/13236/13398/13453), so the Lite campaign scores a
#: different slice of the dataset instead of repeating the same first five rows.
LITE_INSTANCES = (
    "django__django-11099",
    "sympy__sympy-20590",
    "matplotlib__matplotlib-26020",
    "pytest-dev__pytest-11148",
    "scikit-learn__scikit-learn-13496",
)

DATASETS = {
    "swe-bench": ("benchmarks/configs/ornith_30b.json", "swebench", "swe-bench"),
    "swebench": ("benchmarks/configs/ornith_30b.json", "swebench", "swe-bench"),
    # Lite draws a *different* five instances than Verified's first five: the two
    # datasets share their ordering, so a plain --limit 5 would score the same
    # instances twice and say nothing new.
    "swe-bench-lite": ("benchmarks/configs/ornith_30b.json", "swebench",
                       "swe-bench-lite",
                       {"dataset": "SWE-bench/SWE-bench_Lite",
                        "task_ids": LITE_INSTANCES}),
    "swebench-lite": ("benchmarks/configs/ornith_30b.json", "swebench",
                      "swe-bench-lite",
                      {"dataset": "SWE-bench/SWE-bench_Lite",
                       "task_ids": LITE_INSTANCES}),
    # The full 300-instance Lite split (no task_ids); for a real full run, not
    # the five-instance smoke campaign above.
    "swe-bench-lite-full": ("benchmarks/configs/ornith_30b.json", "swebench",
                            "swe-bench-lite-full",
                            {"dataset": "SWE-bench/SWE-bench_Lite"}),
    "terminalbench-2.1": ("benchmarks/configs/terminal_bench_21.json",
                          "terminal-bench", "terminalbench-2.1"),
    "terminal-bench-2.1": ("benchmarks/configs/terminal_bench_21.json",
                           "terminal-bench", "terminalbench-2.1"),
    # One cached, fast 2.1 task, for scoring the Terminal-Bench path without
    # paying for an image build or for the whole three-task list.
    "terminalbench-2.1-bn": ("benchmarks/configs/terminal_bench_21.json",
                             "terminal-bench", "terminalbench-2.1-bn",
                             {"task_ids": ["bn-fit-modify"]}),
    # Three 2.1 tasks whose .sif is already cached (so the campaign pays for no
    # image build) with the agent budget at the task's own 4x -- 900 s x 4 is
    # exactly the config's `agent_timeout_sec` (3600 s) ceiling, so a trial can
    # never outlive an hour. The config's own 6x (5400 s) is the one that made
    # `adaptive-rejection-sampler` burn 90 min without a score.
    "terminalbench-2.1-3": ("benchmarks/configs/terminal_bench_21.json",
                            "terminal-bench", "terminalbench-2.1-3",
                            {"task_ids": ["adaptive-rejection-sampler",
                                          "bn-fit-modify",
                                          "break-filter-js-from-html"],
                             "options": {"agent_timeout_multiplier": 4,
                                         "agent_timeout_sec": 3600}}),
    "terminalbench-2.0": ("benchmarks/configs/ornith_30b.json",
                          "terminal-bench", "terminalbench-2.0"),
    "terminal-bench": ("benchmarks/configs/ornith_30b.json", "terminal-bench",
                       "terminalbench-2.0"),
}

#: ``--mode`` -> (limit, evaluation on?, option overrides).
MODES = {
    "short": (3, False, {}),
    "short_eval": (3, True, {}),
    "full": (None, True, {"agent_timeout_sec": 3600, "test_timeout_sec": 3600,
                          "instance_seconds": 7200, "agent_seconds": 3600}),
}

AGENT_CHOICES = ("mini-code", "pi", "claude-code", "opencode", "all")
ALL_AGENTS = ("mini-code", "pi", "claude-code", "opencode")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="benchmarks/run_benchmarks.py",
        description="Run one benchmark: pick a dataset, an agent and a mode.")
    parser.add_argument("--dataset", "-d", required=True, choices=sorted(DATASETS),
                        help="swe-bench | swe-bench-lite | terminalbench-2.1 | terminalbench-2.0")
    parser.add_argument("--agent", "-a", default="all", choices=AGENT_CHOICES,
                        help="mini-code | pi | claude-code | opencode | all (default: all)")
    # Both spellings are accepted on purpose: `--mode` in documentation, `-mode`
    # is what people type after reading a single-dash example.
    parser.add_argument("--mode", "-mode", "-m", dest="mode",
                        default="short_eval", choices=sorted(MODES),
                        help="short | short_eval | full (default: short_eval)")
    parser.add_argument("--limit", type=int, default=None,
                        help="override the mode's task limit")
    parser.add_argument("--run-id", default=None,
                        help="campaign name (default: <dataset>-<agent>-<mode>-<time>)")
    parser.add_argument("--results-dir", default="results",
                        help="where the campaign directory and CSV go (default: results)")
    parser.add_argument("--config", default=None,
                        help="use this run config instead of the dataset's default "
                             "(e.g. one generated for another model)")
    parser.add_argument("--n-concurrent", type=int, default=None,
                        help="override concurrency")
    parser.add_argument("--agent-timeout-multiplier", type=float, default=None,
                        help="scale the task's own agent budget (e.g. 1 = 900 s)")
    parser.add_argument("--setting", action="append", default=None,
                        metavar="NAME",
                        help="only these agent settings (repeatable; default: "
                             "every setting the config lists for the agent). "
                             "Use 'all' to run every setting.")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands and the summary path, run nothing")
    parser.add_argument("--scratch-dir", default=None,
                        help="where container images are unpacked (default: "
                             "$BENCHMARK_SCRATCH, else <results-dir>/.scratch)")
    return parser


def configure_scratch(directory, scratch_dir=None):
    """Point Apptainer's temporary and cache directories at real disk.

    A container image is unpacked into ``APPTAINER_TMPDIR``, and ``/tmp`` is
    routinely a 1 GB partition: pulling a SWE-bench image there fails with
    ``no space left on device`` while unpacking ``miniconda.sh``, and the failure
    looks like a broken dataset rather than a full disk. The same pull on a real
    filesystem takes a minute.
    """
    root = scratch_dir or os.environ.get("BENCHMARK_SCRATCH") or \
        os.path.join(directory, ".scratch")
    for name, sub in (("APPTAINER_TMPDIR", "tmp"),
                      ("APPTAINER_CACHEDIR", "apptainer")):
        path = os.path.join(root, sub)
        os.makedirs(path, exist_ok=True)
        os.environ.setdefault(name, path)
    os.environ.setdefault("SINGULARITY_TMPDIR", os.environ["APPTAINER_TMPDIR"])
    return root


def _timestamp():
    return datetime.datetime.now().strftime("%Y%m%dT%H%M%S")


def build_config(dataset, agent, mode, limit=None, n_concurrent=None,
                 config_path=None, agent_timeout_multiplier=None,
                 settings=None):
    """The config for one agent's run, with the mode applied on top.

    The config file stays the source of truth for models and endpoints; this only
    narrows the matrix to one suite and one agent, and sets the size and the
    evaluation switches that the mode names.
    """
    path, suite_name, label = DATASETS[dataset][:3]
    suite_overrides = DATASETS[dataset][3] if len(DATASETS[dataset]) > 3 else {}
    mode_limit, evaluate, overrides = MODES[mode]
    limit = mode_limit if limit is None else limit

    config = load_config(config_path or path)
    documented = config.to_dict()
    documented.pop("_comment", None)

    agents = documented.get("agents") or []
    if agent != "all":
        agents = [a for a in agents if a.get("name") == agent]
        if not agents:
            raise ConfigError(
                f"agent {agent!r} is not configured in {config_path or path}")

    if settings and not any(str(name).lower() == "all" for name in settings):
        wanted = [str(name) for name in settings]
        available = []
        selected = []
        for entry in agents:
            names = entry.get("settings") or [
                entry.get("setting") or "default"]
            available.extend(names)
            chosen = [name for name in names if name in wanted]
            if not chosen:
                continue
            entry = dict(entry)
            entry.pop("setting", None)
            entry["settings"] = chosen
            selected.append(entry)
        missing = [name for name in wanted if name not in available]
        if missing:
            raise ConfigError(
                f"setting(s) {', '.join(missing)} are not configured for "
                f"agent {agent!r} in {config_path or path} (available: "
                f"{', '.join(dict.fromkeys(available))})")
        agents = selected
        if not agents:
            raise ConfigError(
                f"the settings filter selected no {agent!r} trials")

    documented["agents"] = agents

    suites = []
    for suite in documented.get("suites") or []:
        if suite.get("name") != suite_name:
            continue
        suite = dict(suite)
        # Read the config's options *before* the update below replaces the dict:
        # a dataset entry may narrow them (e.g. a cheaper agent timeout for a
        # smoke run) and merging keeps `dataset_dir` and the harness binary, which
        # a caller naming one flag should not have to repeat.
        base_options = dict(suite.get("options") or {})
        suite.update(suite_overrides)
        if limit is not None:
            suite["limit"] = limit
        options = base_options
        if isinstance(suite_overrides.get("options"), dict):
            options.update(suite_overrides["options"])
        if n_concurrent is not None:
            options["n_concurrent"] = n_concurrent
            options["max_workers"] = n_concurrent
        if agent_timeout_multiplier is not None:
            options["agent_timeout_multiplier"] = float(agent_timeout_multiplier)
        if suite_name == "swebench":
            options["skip_evaluation"] = not evaluate
            if "instance_seconds" in overrides:
                options["instance_seconds"] = overrides["instance_seconds"]
        else:
            if "agent_timeout_sec" in overrides:
                options["agent_timeout_sec"] = overrides["agent_timeout_sec"]
        if evaluate and "test_timeout_sec" in overrides:
            options["test_timeout_sec"] = overrides["test_timeout_sec"]
        suite["options"] = options
        suites.append(suite)
    if not suites:
        raise ConfigError(f"suite {suite_name!r} is not in {config_path or path}")
    documented["suites"] = suites
    return parse_config(documented), suite_name, label


def main(argv=None):
    args = build_parser().parse_args(argv)
    label = DATASETS[args.dataset][2]
    agents = list(ALL_AGENTS) if args.agent == "all" else [args.agent]
    run_id = args.run_id or f"{label.replace('.', '_')}-{args.agent}-{args.mode}-{_timestamp()}"
    directory = os.path.join(args.results_dir, run_id)
    summary_path = os.path.join(directory, summary_module.SUMMARY_FILENAME)

    prepared = []
    try:
        for agent in agents:
            config, suite_name, _ = build_config(
                args.dataset, agent, args.mode, limit=args.limit,
                n_concurrent=args.n_concurrent,
                agent_timeout_multiplier=args.agent_timeout_multiplier,
                config_path=args.config, settings=args.setting)
            problems = validate_config(config, check_env=not args.dry_run)
            if problems:
                raise ConfigError("; ".join(problems))
            prepared.append((agent, config, suite_name))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PROBLEM

    scratch = configure_scratch(directory, args.scratch_dir)
    print(f"dataset: {label}   mode: {args.mode}   agents: {', '.join(agents)}")
    print(f"scratch:  {scratch}")
    print(f"campaign: {directory}")
    print(f"summary:  {summary_path}")

    rows = []
    metric_paths = []
    for agent, config, suite_name in prepared:
        agent_dir = os.path.join(directory, agent)
        trials = config.trials(suites=[suite_name])
        if not trials:
            print(f"error: agent {agent!r} produced no trials for {suite_name}",
                  file=sys.stderr)
            return EXIT_PROBLEM
        # The campaign directory *is* this agent's output dir, so the prepared
        # inputs and the run directory line up (`prepare` writes under
        # <output_dir>/_prepare/<trial>, a run reads <output_dir>/<run>/<trial>`).
        config.output_dir = agent_dir
        # Materialising the dataset is a separate, cacheable step: doing it once
        # per agent is what keeps a run from dying with "no instance list" after
        # the containers were already set up.
        if not args.dry_run and _cmd_prepare(config, trials) != EXIT_OK:
            print(f"error: could not prepare inputs for {agent}", file=sys.stderr)
            return EXIT_PROBLEM
        _reuse_prepared_inputs(config, trials)
        runner = Runner(config, dry_run=args.dry_run, output=directory)
        if args.dry_run:
            for message in runner.plan(trials):
                print(message)
            rows.append(summary_module.row_for(
                label, agent, args.mode, f"{run_id}/{agent}", [], status="dry-run"))
            continue
        runner.run(trials, run_id=agent)
        outcomes = summary_module.read_run_outcomes(runner.run_dir(agent))
        token_usage = summary_module.read_vllm_token_usage(runner.run_dir(agent))
        rows.append(summary_module.row_for(
            label, agent, args.mode, f"{run_id}/{agent}", outcomes,
            token_usage=token_usage))
        metric_paths.append(os.path.join(runner.run_dir(agent), "metrics.csv"))

    if args.dry_run:
        dry_dir = os.path.join(args.results_dir, "_dry_run", run_id)
        summary_module.write_summary(dry_dir, rows)
        print(f"(dry run) would write {summary_path}")
        return EXIT_OK

    metrics_path = metrics_module.merge_metrics(
        metric_paths, os.path.join(directory, "metrics.csv"))
    print(f"metrics: {metrics_path}")
    path = summary_module.write_summary(directory, rows)
    with open(path, encoding="utf-8") as handle:
        print()
        print(handle.read().rstrip())
    print(f"\nsummary written to {path}")
    bad = [row for row in rows if row.get("status") not in ("ok",)]
    return EXIT_OK if not bad else EXIT_PROBLEM


__all__ = ["ALL_AGENTS", "DATASETS", "MODES", "build_config", "build_parser",
           "main"]
