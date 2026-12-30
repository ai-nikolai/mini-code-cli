"""mini-code adapter, including the "different settings" matrix.

mini-code is driven exactly as a user would drive it -- ``python -m
mini_code_cli`` with a ``--prompt`` -- so the benchmark measures the shipped CLI
rather than a benchmark-only code path.

The presets are the experiment. Each one turns on one *capability* of the agent
and nothing else, so a difference in success rate can be attributed to it:

======================  ====================================================
``default``             the bare agent: no shell, no plan, no sub-agents
``auto-shell``          ``--auto-mode --enable-shell --sudo``: unattended
                        shell access (safe only inside the disposable
                        benchmark container -- ``--sudo`` is what makes a
                        prompt-free run possible)
``plan``                ``--plan``: goal/plan tracking across turns
``subagents``           ``--enable-subagents``: delegation to the built-in
                        sub-agents
``skills``              ``--skills``: the reusable-skill directory
``long-context``        a high ``--max-context-tokens``: compact late, to
                        separate "ran out of context" from "could not solve"
``short-tool-timeout``  ``--tool-timeout 30``: fail fast on hung commands
``all``                 the kitchen sink (plan + subagents + shell + sudo)
``swe``                 the benchmark setting: unattended shell + sudo, a
                        200k context, a 32k reply budget and long tool/LLM
                        timeouts
``swe-compaction-predict-files``
                        ``swe`` + ``--compaction-strategy predict-files``
``swe-compaction-predict-messages``
                        ``swe`` + ``--compaction-strategy predict-messages``
``swe-plan``            ``swe`` + ``--plan --plan-strategy plan-verify-step``:
                        the original plan loop, pinned explicitly so the
                        benchmark keeps measuring the same behaviour now that
                        ``plan-verify`` is the CLI default
``swe-plan-verify``     ``swe`` + ``--plan --plan-strategy plan-verify``
``swe-plan-verify-nudge``
                        ``swe-plan-verify`` + ``--allow-nudge --nudge-limit 1``
``swe-open-plan``       ``swe`` + ``--plan --plan-strategy open-plan``
``swe-compaction-predict-files-plan-verify``
                        the two best strategy choices combined:
                        ``--compaction-strategy predict-files`` +
                        ``--plan --plan-strategy plan-verify``
``swe-background``      ``swe`` + ``--background`` (background shell tasks)
======================  ====================================================

Every preset is also recorded in the run manifest, so a report can say which
setting produced which numbers without re-deriving it from flags.
"""
import os

from .base import AgentAdapter, which, python_interpreter

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


#: The benchmark setting. The strategy presets below are this exact configuration
#: plus one compaction/planning choice, so a comparison changes one variable.
_SWE = {
    "flags": ["--auto-mode", "--enable-shell", "--sudo"],
    "max_context_tokens": 200_000,
    "tool_timeout": 600,
    "llm_timeout": 600,
    # Bounded, reproducible responses: see MiniCodeAgent.argv.
    # 8192 was too tight -- a thinking model spent the whole budget on
    # reasoning and returned no tool call (empty patch, 0 resolved), even with
    # the loop's truncation nudge. Match the 32k output budget used by Claude
    # Code and current local servers, with the same 200k context window.
    "max_tokens": 32_768,
    "temperature": 0.6,
}


class MiniCodeAgent(AgentAdapter):
    #: Session dir handed to the CLI in the SWE-bench agent step (the runner
    #: bind-mounts the per-instance host dir at /out there, so the transcript
    #: survives the container and the default ~/.cache/mini is not touched).
    SWE_SESSION_DIR = "/out/mini-session"
    """The CLI under test."""

    name = "mini-code"
    speaks = "openai"
    install_hint = "pip install -e . (the package this repository ships)"

    settings = {
        "default": {},
        "auto-shell": {"flags": ["--auto-mode", "--enable-shell", "--sudo"]},
        "plan": {"flags": ["--auto-mode", "--plan"]},
        "subagents": {"flags": ["--auto-mode", "--enable-subagents"]},
        "skills": {"flags": ["--auto-mode", "--skills"]},
        "long-context": {"flags": ["--auto-mode"], "max_context_tokens": 131072},
        "short-tool-timeout": {"flags": ["--auto-mode"], "tool_timeout": 30},
        "all": {"flags": ["--auto-mode", "--enable-shell", "--sudo",
                          "--plan", "--enable-subagents"]},
        # The setting a benchmark run wants: unattended, with a shell (an agent
        # that cannot run the failing test cannot check a fix), sudo for the
        # occasional install, a context big enough to hold the file it is editing
        # plus the test output, and tool/LLM timeouts long enough that a slow
        # `pytest` is not recorded as a model failure.
        "swe": dict(_SWE),
        # Cache-preserving prompt shortening without planning: the minimal `swe`
        # cell plus the per-request 32k prompt budget (stable mode is the
        # default, so earlier prompts stay byte-identical for the prefix cache).
        # Isolates prompt cutting from plan mode: compare against `swe`, and the
        # with-plan cell is `swe-plan-verify2-strict-prompt-cut`.
        "swe-prompt-cut": dict(
            _SWE, flags=_SWE["flags"] + ["--prompt-cut-tokens", "32000"]),
        # Two compaction strategies and two planning strategies, each changing
        # exactly one variable relative to `swe`.
        "swe-compaction-predict-files": dict(
            _SWE, compaction_strategy="predict-files"),
        "swe-compaction-predict-messages": dict(
            _SWE, compaction_strategy="predict-messages"),
        # Continuous-memory compaction: no summariser LLM call; old turns page to
        # an append-only log the model reads back with memory_search /
        # memory_read / memory_tail. Paired with `swe` and
        # `swe-plan-verify2-strict` (summarise controls).
        "swe-continuous-memory": dict(
            _SWE, compaction_strategy="continuous_memory"),
        "swe-plan-verify2-strict-continuous-memory": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify"],
            plan_strategy="plan-verify2",
            compaction_strategy="continuous_memory"),
        "swe-plan": dict(
            _SWE, flags=_SWE["flags"] + ["--plan"],
            plan_strategy="plan-verify-step"),
        "swe-plan-verify": dict(
            _SWE, flags=_SWE["flags"] + ["--plan"],
            plan_strategy="plan-verify"),
        "swe-plan-verify-nudge": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--allow-nudge",
                                        "--nudge-limit", "1"],
            plan_strategy="plan-verify"),
        # Settings-branch matrix: verify2, strict verification, dynamic todos
        # and the runtime recovery strategy, each changing one capability.
        "swe-plan-verify-strict": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify"],
            plan_strategy="plan-verify"),
        # Follow-ons from the lean plan-verify control: add the recovery and
        # todo switches one at a time so their effect is attributable.
        "swe-plan-verify-prompt-change": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--runtime-strategy",
                                        "prompt-change"],
            plan_strategy="plan-verify"),
        "swe-plan-verify-prompt-change-strict": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--runtime-strategy", "prompt-change"],
            plan_strategy="plan-verify"),
        "swe-plan-verify-strict-todos": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--dynamic-todo-tracking"],
            plan_strategy="plan-verify"),
        # Complete-ablations set 1: the four missing cells of the
        # strategy x strict x todos x prompt-change grid.
        "swe-plan-verify-todos": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--dynamic-todo-tracking"],
            plan_strategy="plan-verify"),
        "swe-plan-verify-todos-prompt-change": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--dynamic-todo-tracking",
                                        "--runtime-strategy", "prompt-change"],
            plan_strategy="plan-verify"),
        "swe-plan-verify-strict-todos-prompt-change": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--dynamic-todo-tracking",
                                        "--runtime-strategy", "prompt-change"],
            plan_strategy="plan-verify"),
        "swe-plan-verify2-todos-prompt-change": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--dynamic-todo-tracking",
                                        "--runtime-strategy", "prompt-change"],
            plan_strategy="plan-verify2"),
        # Complete-ablations set 2: the reply/context budget 2x2. 32k/200k is
        # the existing control; these are the three missing cells.
        "swe-plan-verify-8k-200k": dict(
            _SWE, flags=_SWE["flags"] + ["--plan"],
            plan_strategy="plan-verify",
            max_tokens=8_192, max_context_tokens=200_000),
        "swe-plan-verify-32k-131k": dict(
            _SWE, flags=_SWE["flags"] + ["--plan"],
            plan_strategy="plan-verify",
            max_tokens=32_768, max_context_tokens=131_072),
        "swe-plan-verify-8k-131k": dict(
            _SWE, flags=_SWE["flags"] + ["--plan"],
            plan_strategy="plan-verify",
            max_tokens=8_192, max_context_tokens=131_072),
        "swe-plan-verify2": dict(
            _SWE, flags=_SWE["flags"] + ["--plan"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-strict": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify"],
            plan_strategy="plan-verify2"),
        # Prompt-budget and tool-grounded verification ablations.
        "swe-plan-verify2-strict-prompt-cut": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--prompt-cut-tokens", "32000",
                                        "--verify-context-tokens", "12000"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-strict-grounded": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--grounded-verify"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-strict-cut-grounded": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--prompt-cut-tokens", "32000",
                                        "--verify-context-tokens", "12000",
                                        "--grounded-verify"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-todos": dict(
            _SWE, flags=_SWE["flags"] + ["--plan",
                                        "--dynamic-todo-tracking"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-strict-todos": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--dynamic-todo-tracking"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-prompt-change": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--runtime-strategy",
                                        "prompt-change"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-prompt-change-strict": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--runtime-strategy", "prompt-change"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-prompt-change-strict-todos": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--dynamic-todo-tracking",
                                        "--runtime-strategy", "prompt-change"],
            plan_strategy="plan-verify2"),
        "swe-plan-verify2-prompt-change-strict-todos-nudge": dict(
            _SWE, flags=_SWE["flags"] + ["--plan", "--strict-verify",
                                        "--dynamic-todo-tracking",
                                        "--runtime-strategy", "prompt-change",
                                        "--allow-nudge", "--nudge-limit", "1"],
            plan_strategy="plan-verify2"),
        "swe-open-plan": dict(
            _SWE, flags=_SWE["flags"] + ["--plan"],
            plan_strategy="open-plan"),
        # The two winners from the first clean comparison, combined.
        "swe-compaction-predict-files-plan-verify": dict(
            _SWE, flags=_SWE["flags"] + ["--plan"],
            compaction_strategy="predict-files",
            plan_strategy="plan-verify"),
        "swe-background": dict(
            _SWE, flags=_SWE["flags"] + ["--background"]),
    }

    def argv(self, prompt, model, workspace=None, container=False,
             session_dir=None):
        """``python -m mini_code_cli --prompt ...``, mirroring a real invocation.

        ``--url`` is the *server root* (``http://host:port``): the CLI appends
        ``/v1/chat/completions`` itself, so a configured ``.../v1`` base URL is
        trimmed here rather than producing ``/v1/v1/...``.
        """
        options = self.options()
        argv = [
            _interpreter(self.options(), container), "-m", "mini_code_cli",
            "--prompt", prompt,
            "--url", _server_root(model.base_url),
            "--model", model.model,
        ]
        if workspace:
            argv += ["--allowed-dir", str(workspace)]
        if session_dir:
            # Give the CLI its own session dir instead of the default
            # ~/.cache/mini/sessions, which the container's bound $HOME would
            # otherwise share with the live (production) sessions.
            argv += ["--cache-dir", str(session_dir)]
        if options.get("max_context_tokens"):
            argv += ["--max-context-tokens", str(options["max_context_tokens"])]
        if options.get("compaction_strategy"):
            argv += ["--compaction-strategy",
                     str(options["compaction_strategy"])]
        if options.get("plan_strategy"):
            argv += ["--plan-strategy", str(options["plan_strategy"])]
        if options.get("tool_timeout"):
            argv += ["--tool-timeout", str(options["tool_timeout"])]
        if options.get("llm_timeout"):
            argv += ["--llm-timeout", str(options["llm_timeout"])]
        # A thinking model will happily spend 40+ minutes in *one* reasoning
        # stream (measured: a single request still generating after 30 min while
        # the rest of the server answered four requests in twenty seconds), which
        # makes a campaign unrunnable. Cap the response and pin the sampling so
        # two runs of the same benchmark are comparable.
        if options.get("max_tokens"):
            argv += ["--max-tokens", str(options["max_tokens"])]
        if options.get("temperature") is not None:
            argv += ["--temperature", str(options["temperature"])]
        argv += list(options.get("flags", []))
        # The shared preamble (benchmarks/agents/agent.md), read by the CLI itself
        # and inserted right after the system prompt.
        preamble = self.agent_md(container=container)
        if preamble:
            argv += ["--agent-md", preamble]
        if model.api_key_env:
            # Pass the key by *reference*: the runner expands {env:NAME} at exec
            # time, so the value never appears in the command line, in `ps`, or in
            # the recorded plan.
            argv += ["--api-key", _env_placeholder(model.api_key_env)]
        return argv

    def env(self, model):
        """The API key the CLI should read, without copying its value around."""
        if not model.api_key_env:
            return {}
        # A literal placeholder: mini_code_cli reads the flag value, so the
        # runner substitutes {env:NAME} at execution time (see runner.expand_env).
        return {model.api_key_env: _env_placeholder(model.api_key_env)}

    def harness_selection(self, model):
        """TB/harbor agent selection, with a container-local session dir.

        Harbor (like apptainer) binds the host $HOME, so mini-code's default
        ~/.cache/mini/sessions would write benchmark sessions into the live
        production cache. /tmp is container-local and disposable.
        """
        selection = super().harness_selection(model)
        kwargs = dict(selection.get("kwargs") or {})
        template = list(kwargs.get("argv_template") or [])
        if "--cache-dir" not in template:
            template += ["--cache-dir", "/tmp/mini-session"]
        kwargs["argv_template"] = template
        selection["kwargs"] = kwargs
        return selection

    def harbor_python_path(self):
        """The *package* directory, not the repository.

        Harbor uploads this tree into the task container before the agent runs.
        Handing it the repository root shipped `.git`, the task checkouts and the
        multi-hundred-MB SIF cache along with it: 860 MB per task, which is what
        made the TB environment start hit its one-hour budget while the server sat
        idle at "Uvicorn running". Only the package needs to travel.
        """
        package_path = self.options().get("package_path")
        return (str(package_path) if package_path
                else os.path.join(_REPO_ROOT, "mini_code_cli"))

    def container_mounts(self):
        return [(_REPO_ROOT, "/opt/mini-code:ro")]

    def container_env(self, model):
        env = dict(self.env(model))
        # The package is not in the instance images; it is bind-mounted instead
        # so the agent that runs is this checkout, not a stale wheel.
        env["PYTHONPATH"] = "/opt/mini-code"
        return env

    def preflight(self, model, require_binary=True):
        problems = super().preflight(model)
        if require_binary and not which(python_interpreter()):
            problems.append(f"agent {self.label!r}: no python interpreter found")
        return problems

    def metadata(self):
        payload = super().metadata()
        payload["invocation"] = "python -m mini_code_cli --prompt ..."
        return payload


def _interpreter(options, container):
    """Which ``python`` to name.

    On the host that is this interpreter (so an editable checkout is used); in a
    task container it must be the image's ``python3``, because the host's absolute
    path does not exist there. ``options.python`` overrides both.
    """
    if options.get("python"):
        return str(options["python"])
    return "python3" if container else python_interpreter()


def _server_root(base_url):
    """``http://host:port/v1`` -> ``http://host:port`` (the CLI adds the path)."""
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        return url[: -len("/v1")]
    return url


def _env_placeholder(name):
    """A cli value the runner expands from the environment at exec time."""
    return "{env:%s}" % name
