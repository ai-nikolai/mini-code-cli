"""mini_code_cli.agent_loop -- the interactive agent loop.

Usage:
    mini-code

This module owns the top-level CLI: argument parsing, the welcome/help banners
and the :class:`AgentSession` that drives the read-input -> call-the-LLM -> run
tool-calls -> persist loop.

The pieces that had grown organically inside this file have been extracted into
smaller, focused modules so each concern is easy to read and test:

  * :mod:`mini_code_cli.persistence` -- session histories / recorder / usage on disk.
  * :mod:`mini_code_cli.sandbox`     -- the ``--allowed-dir`` path sandbox.
  * :mod:`mini_code_cli.permissions` -- pure "does this need a prompt?" helpers.
  * :mod:`mini_code_cli.runner`      -- running a tool with a wall-clock timeout.
  * :mod:`mini_code_cli.config`      -- shared default settings.
  * :mod:`mini_code_cli.subagents`   -- delegating a task to a sub-agent.
  * :mod:`mini_code_cli.skills`      -- the ``.mini`` skills feature.

The helpers the test-suite imports from here are re-exported through
``__all__``, so ``from mini_code_cli.agent_loop import save_history, ...`` works
without the tests reaching into every module.
"""

import os
import sys
import json
import re
import time
import argparse
import subprocess

from . import background as background_mod
from . import persistence as persistence_mod
from . import prompts
from . import prompt_cut
from . import shell_safety_utils
from . import tools
from . import utils
from .utils import oneline, plural, usage_int
from . import ui
from . import tui as tui_mod
from . import subagents
from . import skills
from . import agent_files
from . import compaction as compaction_mod
from . import continuous_memory as continuous_memory_mod
from . import media
from . import event_log as event_log_mod
from . import planning
from . import recovery
from . import plan as plan_utils
from . import settings as settings_mod
from . import tokens as tokens_mod
from . import todos as todos_mod
from .config import (
    DEFAULT_CACHE_LOCATION,
    DEFAULT_MODEL_URL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOOL_TIMEOUT,
    TOOL_TIMEOUT_MAX,
    DEFAULT_HTTP_TIMEOUT,
    compaction_budget,
    next_tool_timeout,
    default_max_output_tokens,
)
from .persistence import (
    save_history,
    save_summary,
    save_usage_segment,
    save_total_usage,
    load_history_with_index,
    load_summary_from_dir,
    load_usage_segment,
    load_total_usage_from_dir,
    delete_segments_above,
    history_segment_indices,
    empty_usage,
    find_last_session_dir,
    save_last_session_pointer,
    accumulate_usage,
    generate_unique_id,
    resolve_session_dir,
    write_session_info,
)
from .sandbox import is_within_allowed_dir, tool_paths_are_allowed, _FILE_TOOL_PATH_ARGS
from .permissions import (
    needs_permission,
    shell_execution_enabled,
    shell_forces_ask_permission,
    sudo_disables_prompts,
)
from .runner import call_function_with_timeout


__all__ = [
    # re-exported helpers (imported from here by the test-suite)
    "is_within_allowed_dir",
    "tool_paths_are_allowed",
    "_FILE_TOOL_PATH_ARGS",
    "maybe_compact",
    "accumulate_usage",
    "shell_forces_ask_permission",
    "shell_execution_enabled",
    "sudo_disables_prompts",
    "needs_permission",
    "call_function_with_timeout",
    "save_history",
    "save_summary",
    "generate_unique_id",
    "find_last_session_dir",
    # public classes / entry points
    "AgentSession",
    "main",
    "parse_args",
]


# ---------------------------------------------------------------------------
# recorder helpers (shared by the class and the tests)
# ---------------------------------------------------------------------------

def _safe_int(value, default=0):
    """Coerce ``value`` to ``int``, returning ``default`` when that is impossible.

    Used by the *display / navigation* paths, which read a recorder that was
    already validated at restore time but may have been hand-edited since: a
    ``/history`` listing must render a junk field rather than crash the CLI.
    A restore itself never comes through here -- it validates strictly instead
    (see ``AgentSession._validate_records``).
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    # ``prog`` is pinned so ``--help`` reads the same whether the agent was
    # started through the ``mini-code`` script, ``python -m mini_code_cli`` or
    # a test harness (without it, the usage line said ``__main__.py``).
    parser = argparse.ArgumentParser(
        prog="mini-code",
        description="Agent loop for interacting with a language model")
    # MODEL / LLM related
    parser.add_argument("--url", type=str, default=f"{DEFAULT_MODEL_URL}", help=f"API host, default={DEFAULT_MODEL_URL}")
    parser.add_argument("--max-tokens", type=int, default=None, help="Maximum tokens for a single LLM response (the reply budget). Unset (default): 32768 for a large-context model, clamped to half the model's context window. It is also used as the output headroom reserved when deriving the compaction limit from the model's context window.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help=f"Temperature for LLM, default={DEFAULT_TEMPERATURE}")
    parser.add_argument("--model", type=str, help="Model name, default=None")
    parser.add_argument("--api-key", type=str, default=None, help="API key for authentication. If not set, it tries to find it in env variable: MINI_CODE_API_KEY.")

    # Other settings:
    parser.add_argument("--cache-dir", type=str, help=f"The cache dir for the session histories. default={DEFAULT_CACHE_LOCATION}")
    parser.add_argument("--session-namespace", type=str, default=None,
                        help="Scope this process's session storage: the per-project .mini directory becomes .mini-<name> (resume pointer, skills, shell-output) and the default cache dir becomes ~/.cache/mini-<name>/sessions, so separate purposes (e.g. --session-namespace bench, --session-namespace dev) never share sessions with the live one. Default: $MINI_CODE_SESSION_NAMESPACE, else unset.")
    parser.add_argument("--no-settings", action="store_true", help="Do not load, prompt for, or save session settings. Useful for CI and benchmark runs.")
    parser.add_argument("--restore-session", type=str, help="A previous session to continue: its directory (e.g. ~/.cache/mini/sessions/1792028090823027-a9d77653/) or a bare session id under --cache-dir. A session folder must hold a summary_history.json recorder plus the history_{n}.json segment it names; anything else starts a fresh session.")
    parser.add_argument("-l","--load-last-session", action="store_true", help="Continue the most recent previous session recorded in the --allowed-dir .mini pointer, in place and without the resume prompt, instead of starting fresh. --restore-session takes precedence if also given.")

    # Agent behaviour related
    parser.add_argument("--system-prompt", type=str, help="Replace system prompt, with a custom system prompt.")
    parser.add_argument("-a", "--auto-mode", action="store_true", help="Whether to run the agent in `auto-mode'. Or default: `manual-mode'.")
    parser.add_argument("--agent-md", type=str, help="If the agent should use an agent-md file... (it will added after system message.)")
    parser.add_argument("--prompt", type=str, help="An initial prompt from the user...")

    # Agent permissions related
    parser.add_argument("--ask-permission", action="store_true", help="Ask for permission before any tool call.")
    parser.add_argument("--sudo", action="store_true", help="DANGEROUS: never ask for permission. Every non-destructive tool call and shell command runs automatically without confirmation. Destructive (DENY-tier) commands are still refused.")
    parser.add_argument("--allowed-dir", type=str, default=".", help="Allowed directory for file operations, default='./'")
    parser.add_argument("--full-file-access", dest="full_file_access", action="store_true", help="Full File Access Mode: allow file tools and shell working directories to access paths outside --allowed-dir. Shell safety and permission prompts still apply.")
    parser.add_argument("-s", "--enable-shell", action="store_true", help="Allow shell execution. default= False")
    parser.add_argument("-g","--enable-subagents", action="store_true", help="Allow the agent to delegate work to sub-agents (exposed as extra tools). default= False")
    parser.add_argument("--skills", dest="enable_skills", action="store_true", help="Enable the skills feature: a local .mini directory (inside --allowed-dir) of skill.md files, skill sub-dirs, a high-level SKILLS.md summary, and executable Python scripts, exposed to the agent as list_skills/read_skill/create_skill/run_skill tools. default= False")
    parser.add_argument("--llm-timeout", type=int, default=DEFAULT_HTTP_TIMEOUT, help=f"HTTP timeout in seconds for LLM requests (reasoning models can be slow). default={DEFAULT_HTTP_TIMEOUT}")
    parser.add_argument("--tool-timeout", type=int, default=DEFAULT_TOOL_TIMEOUT, help=f"Timeout in seconds for a single tool call. default={DEFAULT_TOOL_TIMEOUT}")
    parser.add_argument("--max-context-tokens", type=int, default=None, help="Input-token budget before the conversation is compacted into a summary. This is the primary compaction trigger: it is compared against the projected size of the next request (the server-reported prompt tokens, plus an estimate for whatever was appended since) plus the output reserve (--max-tokens, or a default). Unset (default): derived from the model's context window minus the output reserve and a safety margin, falling back to a conservative window for unknown models. Lower it to compact sooner.")
    parser.add_argument("--prompt-cut-tokens", type=int, default=0,
                        help="Per-request prompt budget in estimated tokens; clips tool outputs and large messages. 0 (default) disables prompt cutting.")
    parser.add_argument("--prompt-cut-mode", choices=prompt_cut.CUT_MODES,
                        default=prompt_cut.DEFAULT_CUT_MODE,
                        help="stable (default): clip each message once and keep earlier prompts byte-identical for vLLM prefix-cache reuse; sliding: re-clip tool outputs as they age (more recent detail, more cache misses).")
    parser.add_argument("--prompt-cut-old-tool-chars", type=int,
                        default=prompt_cut.DEFAULT_OLD_TOOL_CHARS,
                        help=f"Keep at most this many characters of each old tool output per request. default={prompt_cut.DEFAULT_OLD_TOOL_CHARS}")
    parser.add_argument("--prompt-cut-recent-tool-chars", type=int,
                        default=prompt_cut.DEFAULT_RECENT_TOOL_CHARS,
                        help=f"Keep at most this many characters of each recent tool output per request. default={prompt_cut.DEFAULT_RECENT_TOOL_CHARS}")
    parser.add_argument("--prompt-cut-keep-tool-messages", type=int,
                        default=prompt_cut.DEFAULT_KEEP_TOOL_MESSAGES,
                        help=f"How many recent tool outputs are kept intact. default={prompt_cut.DEFAULT_KEEP_TOOL_MESSAGES}")
    parser.add_argument("--verify-context-tokens", type=int, default=0,
                        help="Token budget for the transcript included in plan/review/verify prompts. 0 (default) keeps the full transcript.")
    parser.add_argument("--verify-command", action="append", default=None,
                        help="Command to run in --allowed-dir before completion verification; its exit code and output are included as ground-truth evidence. Repeatable.")
    parser.add_argument("--grounded-verify", action="store_true",
                        help="Include recent tool outputs and a read-only git status/diff snapshot as ground-truth evidence in the completion verifier prompt.")
    parser.add_argument("--compaction-strategy", choices=compaction_mod.strategy_choices(),
                        default=compaction_mod.DEFAULT_COMPACTION_STRATEGY,
                        help="How to handle history when it reaches the context budget. summarise: LLM summary only (default). predict-files: summary + re-read the files the model predicts it needs. predict-messages: summary + the original messages the model predicts are worth keeping. continuous_memory: no summary; keep an append-only log and page old turns out, with memory_search/memory_read/memory_tail tools.")
    parser.add_argument("-p","--plan", action="store_true", help="Enable plan mode: the agent keeps a CURRENT_PLAN.md (its step-by-step plan, marked finished when the goal is done) and CURRENT_GOAL.md (the user's latest instruction) in the session directory. Also changes how history compaction works.")
    parser.add_argument("--plan-strategy", choices=planning.PLAN_STRATEGIES, default=None,
                        help="Planning strategy (implies --plan when given). plan-verify2 (default): author a plan, verify with a machine-readable DONE/INCOMPLETE verdict and skip the final step on DONE. plan-verify: author a plan, review it, and keep the final step only when it calls a tool. plan-verify-step: same as plan-verify, but always run and keep one final step. open-plan: the agent maintains its own plan document in --allowed-dir/.mini and the loop does not author or review it.")
    parser.add_argument("--strict-verify", action="store_true",
                        help="Use the evidence-based strict verification prompt for every planning verify/review stage (plan-verify, plan-verify2, plan-verify-step) and also verify after open-plan work settles. Unproven requirements count as unfinished.")
    parser.add_argument("--runtime-strategy", choices=recovery.RUNTIME_STRATEGIES,
                        default=recovery.DEFAULT_RUNTIME_STRATEGY,
                        help="Runtime recovery strategy. normal (default): no automatic prompts. prompt-change: after 3 consecutive failures of the same call or tool, prompt the model to rethink its approach. prompt-change-plan: also start a fresh plan for the current goal.")
    parser.add_argument("--allow-nudge", action="store_true",
                        help="Plan mode only: when the model replies without a tool call, ask it to continue (or reply DONE) before running the plan review. Works with every --plan-strategy.")
    parser.add_argument("--nudge-limit", type=int, default=1,
                        help="Maximum continuation nudges per text-only stop with --allow-nudge. default=1")
    parser.add_argument("--scratchpad", action="store_true", help="Give the agent a scratch-pad file in --allowed-dir/.mini (SCRATCHPAD.md) plus permission to create further scratch files there for thoughts, plans and learnings.")
    parser.add_argument("--dynamic-todo-tracking", action="store_true", help="Give the agent a structured, session-local todo list (todo_write/todo_update/todo_list) and a /todo view. Works independently of plan mode and the scratchpad.")
    parser.add_argument("--background", action="store_true", help="Enable background tasks: the agent may start long-running shell commands or sub-agent tasks and inspect/cancel them with the `background` tool and /background. Requires --enable-shell or --enable-subagents. default= False")
    parser.add_argument("--tui", nargs="?", const="on", default="auto",
                        choices=("auto", "on", "off"),
                        help="Fixed-screen TUI: auto (default; only on a known TTY), on, or off. Includes history, scrolling, colours and Shift+Enter multiline input.")
    parser.add_argument("--protocol", action="store_true",
                        help="Run the headless NDJSON protocol on stdin/stdout (used by MoonOceans Agent and other frontends).")
    parser.add_argument("--list-sessions", action="store_true",
                        help="Print a JSON list of stored sessions for --cache-dir and exit.")
    parser.add_argument("--tools-dir", action="append", default=None,
                        help="Load extra tool definitions from a Python file or directory of .py files. Repeatable; MINI_CODE_TOOLS_DIR is also honoured.")

    parser.add_argument("--all", action="store_true", help="Enable: --plan, --enable-subagents, --enable-shell, --skills, --auto-mode, --sudo, --background")
    parser.add_argument("--all-last", action="store_true", help="Enable: --plan, --enable-subagents, --enable-shell, --skills, --auto-mode, --sudo, --background, --load-last-session")
    parser.add_argument("--super", action="store_true",
                        help="The kitchen-sink behaviour preset: --plan with plan-verify2 and strict verification, --enable-shell/--enable-subagents/--skills/--sudo/--background, --auto-mode, --runtime-strategy prompt-change, --dynamic-todo-tracking, and the default nudge/compaction/timeouts/verbose/scratchpad values. It leaves the model, URL and API key untouched.")

    # Output verbosity
    parser.add_argument("--display-mode", choices=("normal", "verbose", "collapsed"),
                        default=None,
                        help="How much of the agent's working is shown. normal (default): turns plus compact tool summaries; verbose: full tool details, notes and token usage; collapsed: one live workings line overwritten as work proceeds, then only the text output.")
    parser.add_argument("--verbose", action="store_true", help="Alias for --display-mode verbose: print full, detailed output.")

    # Fine-tuning / training-data export (reads the session's event log/history).
    parser.add_argument("--export-training", type=str, metavar="SESSION",
                        help="Export clean fine-tuning JSONL from a session directory or id and exit.")
    parser.add_argument("--export-out", type=str, metavar="PATH",
                        help="Output .jsonl path for --export-training (use '-' for stdout).")
    parser.add_argument("--export-mode", choices=("auto", "exact", "transcript"),
                        default="auto",
                        help="Export source: exact request log (default when available) or reconstructed transcript.")
    parser.add_argument("--export-include-aux", action="store_true",
                        help="Include auxiliary LLM calls (plan/review/verify/compaction) in the export.")
    parser.add_argument("--export-include-failed", action="store_true",
                        help="Include failed/truncated/empty responses in the export.")
    parser.add_argument("--export-exclude-compacted", action="store_true",
                        help="Skip examples whose prompt context had been compacted.")
    # Global model providers (providers.json).
    parser.add_argument("--provider", default="",
                        help="Use a named provider from providers.json for URL/model/API key.")
    parser.add_argument("--providers-file", default=None,
                        help="Path to providers.json (default: ~/.config/mini-code/providers.json).")
    parser.add_argument("--list-providers", action="store_true",
                        help="Print configured providers as JSON and exit.")
    parser.add_argument("--export-materialize-images", action="store_true",
                        help="Inline image attachments as data URIs in exported messages.")

    args = parser.parse_args()

    if args.all or args.all_last:
        args.plan = True
        args.enable_subagents = True
        args.enable_shell = True
        args.sudo = True
        args.auto_mode = True
        args.enable_skills = True
        args.background = True

    if args.all_last:
        args.load_last_session = True

    if args.super:
        # A behaviour preset: the model, URL and API key stay exactly as
        # configured on the command line/environment.
        for attr, value in settings_mod.SUPER_PRESET.items():
            setattr(args, attr, value)

    # A planning strategy is only meaningful in plan mode, so asking for one
    # implies the flag (the banner and help then agree with the session).
    if getattr(args, "plan_strategy", None):
        args.plan = True
    # Strict verification only runs in plan mode; enabling it alone should not
    # silently do nothing.
    if getattr(args, "strict_verify", False):
        args.plan = True

    display_raw = getattr(args, "display_mode", None)
    args._display_mode_explicit = (display_raw is not None) or bool(
        getattr(args, "verbose", False))
    if getattr(args, "verbose", False) and display_raw in (None, "normal"):
        display_raw = "verbose"
    args.display_mode = display_raw or "normal"
    if args.display_mode not in ("normal", "verbose", "collapsed"):
        args.display_mode = "normal"
    args.verbose = args.display_mode == "verbose"

    # Session-storage namespace (.mini-<name> + ~/.cache/mini-<name>): keeps
    # benchmark/dev runs from sharing the resume pointer, skills dir and the
    # session cache with the live session.
    namespace = (getattr(args, "session_namespace", None)
                 or os.environ.get("MINI_CODE_SESSION_NAMESPACE", ""))
    if namespace:
        persistence_mod.apply_session_namespace(namespace)
    args.session_namespace = persistence_mod._clean_session_namespace(namespace)

    return args


# ---------------------------------------------------------------------------
# banners / helpers
# ---------------------------------------------------------------------------

def print_help(args, console=None):
    """Print the interactive command list (``/help``)."""
    console = console if console is not None else ui.console
    console.rule("help", fg="cyan")
    if args.auto_mode:
        help_message = ("Auto-mode: the agent keeps calling the LLM until no "
                        "further tool calls are possible.")
    else:
        help_message = "Manual-mode: the agent asks for your input after each LLM prediction."
    console.emit(console.style(help_message, dim=True, fg="cyan"))
    console.emit(console.style("History / navigation commands:", bold=True, fg="cyan"))
    for command, description in (
        ("/history", "list the conversation (turn number, what happened, where)"),
        ("/history <n>", "show the full messages recorded for turn n"),
        ("/history last", "...for the most recent turn"),
        ("/plan", "show the current goal + plan (plan mode only)"),
        ("/skills", "list the .mini skills available to this session"),
        ("/todo", "show the dynamic todo list (/todo clear empties it)"),
        ("/image <path>", "stage an image for the next message (/image clear)"),
        ("/context", "show how the context window is used (tokens + percentages)"),
        ("/compact", "compact the history now instead of waiting for the budget"),
        ("/background [id]", "show foreground activity + background tasks (or one task's output)"),
        ("/settings", "show/change session settings (number or name)"),
        ("/expand [n]", "show the full detail of the nth most recent tool call"),
        ("/skip-plan <prompt>", "send a prompt without generating/reviewing a plan"),
        ("/reset [<n>|last]", "rewind to the end of turn n (drops everything after it);"),
        ("", "a bare /reset only re-saves the current state (no data loss)"),
        ("/clear", "dismiss command output/notices (keeps the conversation)"),
        ("/help", "show this help"),
        ("/quit, /exit", "save the session and exit"),
        ("", "Shift+Enter (or Ctrl-J) inserts a new line; Enter sends."),
    ):
        console.emit(f"  {command:16} {description}")
    if tui_mod.tui_mode(getattr(args, "tui", "auto")) != "off":
        console.emit("  TUI input        ↑/↓ history, ←/→ edit, Home/End, "
                        "Ctrl-A/E/K/U/L.")
    if getattr(args, "enable_subagents", False) or args.verbose:
        console.emit(console.style("Sub-agents:", bold=True, fg="cyan"))
        for sa in subagents.get_registry().values():
            console.emit(f"  {sa.name:16} {sa.description}")
    if getattr(args, "enable_skills", False) or args.verbose:
        console.emit(console.style("Skills:", bold=True, fg="cyan"))
        for name in skills.SKILL_TOOL_NAMES:
            console.emit(f"  {name:16} (from the local .mini directory)")
    console.rule(char="═", fg="cyan")


def print_welcome(allowed_dir, server_url, args, unique_id, cache_dir, model_name=None,
                  console=None):
    """Render the startup info banner through the UI.

    Everything the session was configured with (where it saves, which server and
    model it talks to, and -- most importantly -- whether tools run unattended)
    is summarised in one box before the first prompt, so a surprising setting is
    visible immediately instead of only being discoverable via /help.
    """
    from . import __version__ as version

    if getattr(args, "sudo", False):
        permission_mode = "SUDO MODE: no permission prompts (DENY commands still blocked)."
    elif getattr(args, "ask_permission", False):
        permission_mode = "All tool calls require permission."
    else:
        permission_mode = "Tool calls execute without asking."
    auto_mode = bool(getattr(args, "auto_mode", False))
    agent_mode = "Agent is in auto-mode." if auto_mode else "Agent is in manual-mode."
    shell_mode = "Shell disabled." if not getattr(args, "enable_shell", False) else "Shell enabled."
    compaction_strategy = getattr(
        args, "compaction_strategy", compaction_mod.DEFAULT_COMPACTION_STRATEGY)
    plan_strategy = (getattr(args, "plan_strategy", None)
                     or planning.DEFAULT_PLAN_STRATEGY)
    plan_mode = (bool(getattr(args, "plan", False))
                 or bool(getattr(args, "plan_strategy", None)))

    (console or ui.console).welcome(version, unique_id, cache_dir, allowed_dir,
                                    server_url, model_name, permission_mode,
                                    agent_mode, shell_mode,
                                    compaction_strategy=compaction_strategy,
                                    plan_strategy=plan_strategy,
                                    plan_mode=plan_mode)


# ---------------------------------------------------------------------------
# history compaction
# ---------------------------------------------------------------------------

def _compaction_trigger(messages, token_limit, reserved_output_tokens, current_tokens):
    """Decide whether the history is too big, and say why.

    Token pressure is the *only* trigger: an over-full context window makes the
    next request fail outright, and it is the number of tokens -- not the number
    of turns -- that decides that. A handful of large tool outputs can fill a
    window that a hundred short exchanges would not, so counting messages is a
    poor proxy for it (and compacts perfectly healthy conversations).

    The projection adds ``reserved_output_tokens`` to the current input size,
    because the reply has to fit in the same window: a request that leaves no
    room to answer is already too big.

    Returns ``(triggered, reason)``; ``reason`` is a short human-readable string
    for the console note when it fires.
    """
    if token_limit and int(token_limit) > 0:
        limit = int(token_limit)
        reserve = max(int(reserved_output_tokens or 0), 0)
        tokens = current_tokens
        if tokens is None:
            tokens = tokens_mod.estimate_messages_tokens(messages)
        projected = max(int(tokens), 0) + reserve
        if projected > limit:
            return True, (f"{projected} tokens in, {reserve} reserved for the reply "
                          f"> {limit} budget")
    return False, ""


#: Prefixes of user messages the *loop* injects (plan authoring, review and
#: verification). They are loop bookkeeping, not instructions from the user, so
#: the in-flight-tail scan must skip them when it looks for the turn to carry
#: across a compaction -- otherwise, right after a plan is generated, the plan
#: text would be treated as the user's request and the real instruction
#: summarised away. The matching injection points are in
#: ``_generate_plan_and_inject``, ``_review_plan_completion`` and the
#: ``plan-verify2`` branch of ``_run_turn``.
_LOOP_INJECTED_USER_PREFIXES = (
    "Current plan for the goal (from CURRENT_PLAN.md):",
    "Recovery plan for the goal:",
    "Plan completion summary (from CURRENT_PLAN.md):",
    "Plan verification (from CURRENT_PLAN.md):",
    "Plan verification (open-plan):",
    "Image read from the task:",
    "CONTINUOUS MEMORY CHECKPOINT",
)


def _is_loop_injected(message):
    """Whether ``message`` is a user turn this loop injected, not the user's own."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    content = media.content_text(message.get("content") or "")
    return str(content).lstrip().startswith(_LOOP_INJECTED_USER_PREFIXES)


def _in_flight_tail(messages):
    """Return the messages of the turn that is still in flight, or ``[]``.

    Compaction rewrites the transcript, so whatever it drops is gone from the
    conversation *and* from everything saved afterwards. The last turn is not
    finished work, though: it is either the instruction being answered right now
    (the transcript ends with a ``user`` message) or the tool exchange the model
    is waiting on (it ends with a ``tool`` result). Either way it has to be
    carried across verbatim, or the model answers the summary instead of the
    user's request -- and the typed line never reaches the recorder, the new
    segment or a later restore.

    The suffix starts at the last *real* ``user`` message, which always begins a
    self-contained turn: every ``assistant`` tool call inside it is followed by
    its ``tool`` results, so the slice is a valid transcript on its own. User
    turns injected by the loop itself (plan authoring / review) are skipped so
    they cannot be mistaken for the request being answered.

    ``[]`` when the transcript already ends with an ``assistant`` reply: that
    turn is answered, and re-sending it would ask the model to answer it twice.
    """
    if not messages:
        return []
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") == "assistant":
        return []
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if (isinstance(message, dict) and message.get("role") == "user"
                and not _is_loop_injected(message)):
            return list(messages[index:])
    return []


#: Cap the transcript portion of the summariser prompt. A summary request that
#: repeats the whole over-long history can hit the model's hard context limit
#: itself (observed at ~261k input tokens), leaving every later request stuck.
MAX_SUMMARY_PROMPT_TOKENS = 50_000

#: Headroom for the summary template, the reply, and token-estimate error.
SUMMARY_PROMPT_HEADROOM_TOKENS = 4_096


def maybe_compact(messages, server_url, model, api_key, llm_timeout, token_stats,
                  history_index=0, token_limit=None, reserved_output_tokens=0,
                  current_tokens=None, plan_hook=None, console=None, preserve=(),
                  strategy=compaction_mod.DEFAULT_COMPACTION_STRATEGY,
                  prediction_hook=None, event_log=None):
    """Compact the conversation history once it no longer fits the context window.

    Long (especially auto-mode) sessions can overflow the model's context window.
    The trigger is the *projected input size* of the next request -- the estimate
    for ``messages`` (or ``current_tokens``, a better number the caller already
    has) plus ``reserved_output_tokens`` headroom for the reply -- compared
    against ``token_limit``. Nothing else triggers compaction: in particular the
    number of messages is not a criterion. Compaction is then done by asking the
    LLM to summarize the history and replacing the old turns with that summary,
    keeping the original system prompt as the first message *and the turn that is
    still in flight* (see :func:`_in_flight_tail`) verbatim after it -- a summary
    of the user's current request is not the request. The compaction call
    itself is a single, tool-free request, so it cannot trigger further tool
    calls or recurse into compaction.

    ``token_limit=None`` disables the guard entirely (a no-op, useful to callers
    that only sometimes enable compaction). See :func:`_compaction_trigger`.

    ``plan_hook`` is an optional callable the caller supplies only when running
    under plan mode (in practice ``AgentSession._handle_compaction``). After the
    summary is built the hook re-injects the running goal + plan so the compacted
    messages carry them forward. It receives the compacted list *and* the
    in-flight tail (see below) and must update the compacted list in place,
    because that list is what gets returned to the caller. Passing it in --
    instead of referencing the owning session -- keeps ``maybe_compact`` a
    small, module-level, network-free helper that the test-suite can import and
    exercise directly.

    ``preserve`` is a sequence of messages that must survive the rollover
    verbatim, inserted right after the system prompt (in practice the
    ``--agent-md`` preamble, which is a user turn rather than part of the system
    prompt). Without it a compaction could summarise away the file's standing
    instructions.

    ``strategy`` selects what else survives besides the summary (see
    :mod:`mini_code_cli.compaction`). ``prediction_hook`` is the owning
    session's ``(strategy, context) -> messages`` callback: it performs the
    strategy's LLM call / tool execution and returns the messages to insert
    after the summary, before the plan hook and the in-flight tail. A strategy
    failure (network, bad prediction) is reported and degrades to a plain
    summary; it never breaks the rollover.
    """
    # ``console`` defaults to None so callers may omit it, but every branch below
    # reports through a console. Falling back to the shared one keeps the
    # documented signature usable -- without this a bare maybe_compact() call hit
    # "'NoneType' object has no attribute 'start_thinking'" inside the try block,
    # which the except then swallowed as a failed compaction.
    if console is None:
        console = ui.console

    triggered, reason = _compaction_trigger(
        messages, token_limit, reserved_output_tokens, current_tokens)
    if not triggered:
        # No compaction: keep the same segment (history_index) and signal the
        # caller with (messages, did_compact=False, unchanged_index). Returning
        # the full triple here is required -- callers unpack all three, so a
        # bare messages would crash them.
        return messages, False, history_index

    # The turn this step is answering -- the instruction just typed, or the tool
    # exchange the model is waiting on -- is carried across the rollover (see
    # :func:`_in_flight_tail`). It is computed *before* the slow summary call so
    # the console can tell the user right away that nothing they just sent is at
    # stake; a compaction note that stays silent about that is exactly what makes
    # the rollover look like it might have eaten the message.
    tail = _in_flight_tail(messages)
    kept_note = (f" The current turn ({plural(len(tail), 'message')}) is kept "
                 f"verbatim." if tail else "")

    try:
        use_summary = compaction_mod.uses_summary(strategy)
        if use_summary:
            console.note(
                f"Compacting the conversation: {plural(len(messages), 'message')} "
                f"-> a summary ({reason}).{kept_note}", "warn")
        else:
            console.note(
                f"Paging the conversation to continuous memory: "
                f"{plural(len(messages), 'message')} ({reason}).{kept_note}",
                "warn")

        summary = ""
        if use_summary:
            summary_budget = min(
                int(token_limit or MAX_SUMMARY_PROMPT_TOKENS),
                MAX_SUMMARY_PROMPT_TOKENS)
            summary_budget = max(
                4_096,
                summary_budget - int(reserved_output_tokens or 0)
                - SUMMARY_PROMPT_HEADROOM_TOKENS)
            try:
                summary_prompt = prompts.compaction_prompt(
                    messages, max_tokens=summary_budget)
            except Exception as exc:
                summary_prompt = ""
                console.note(
                    f"Could not build the summary prompt: {exc}. Using the "
                    f"mechanical fallback summary.", "warn")

            # The summariser sometimes answers with nothing at all, or the request
            # itself fails (network, a context-length 400). An empty/failed summary
            # must never be mistaken for a successful compaction, but keeping the
            # over-long transcript leaves every subsequent request over budget. So
            # retry once, then fall back to a deterministic mechanical summary and
            # still roll the segment over: compaction is the only thing that can
            # recover an already-overflowing history.
            if summary_prompt:
                for attempt in (1, 2):
                    compact_usage = None
                    summary_messages = [{"role": "user", "content": summary_prompt}]
                    request_id = None
                    started = time.monotonic()
                    if event_log is not None:
                        try:
                            request_id = event_log.log_llm_request(
                                "compaction_summary", summary_messages,
                                model=model, server_url=server_url,
                                max_tokens=1024, temperature=0.0,
                                timeout=llm_timeout, segment=history_index)
                        except Exception:
                            request_id = None
                    console.start_thinking("compacting history")
                    try:
                        raw_result = utils.call_openai_server(
                            summary_messages,
                            max_tokens=1024,
                            temperature=0.0,
                            model=model,
                            server_url=server_url,
                            api_key=api_key,
                            timeout=llm_timeout,
                            console=console,
                        )
                        reply, _, compact_usage, _ = utils.unpack_llm_result(
                            raw_result)
                        if request_id is not None:
                            try:
                                content, tool_calls, usage_r, reasoning = \
                                    utils.unpack_llm_result(raw_result)
                                ok = (usage_r is not None or content is not None)
                                event_log.log_llm_response(
                                    request_id, "compaction_summary",
                                    content=content, tool_calls=tool_calls,
                                    usage=usage_r, reasoning_content=reasoning,
                                    ok=ok,
                                    error=None if ok else "llm call failed",
                                    duration_ms=(time.monotonic() - started) * 1000.0)
                            except Exception:
                                pass
                    except Exception as exc:
                        if request_id is not None:
                            try:
                                event_log.log_llm_response(
                                    request_id, "compaction_summary", ok=False,
                                    error=f"{type(exc).__name__}: {exc}",
                                    duration_ms=(time.monotonic() - started) * 1000.0)
                            except Exception:
                                pass
                        console.note(f"Summariser call failed: {exc}", "warn")
                        reply = ""
                    finally:
                        console.stop_thinking()

                    accumulate_usage(token_stats, compact_usage)
                    summary = (reply or "").strip()
                    if summary:
                        break
                    if attempt == 1:
                        console.note("The summariser returned an empty summary; retrying once.", "warn")

            if not summary:
                summary = compaction_mod.fallback_summary(messages)
                console.note(
                    "The summariser did not return usable text; using a mechanical "
                    "fallback summary so the history still shrinks.", "warn")

        system_content = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
        compacted = []
        if system_content:
            compacted.append({"role": "system", "content": system_content})
        # Standing instructions that live outside the system prompt (the
        # ``--agent-md`` preamble is inserted as a user turn) are re-added
        # verbatim, before the summary, so a rollover cannot summarise them away.
        compacted.extend(dict(message) for message in (preserve or ()))
        if use_summary:
            compacted.append({
                "role": "user",
                "content": f"Here is a summary of our earlier conversation so far:\n{summary}",
            })

        # Strategy-specific context goes right after the summary (or replaces it
        # for no-summary strategies like continuous_memory) and before the plan
        # and the in-flight turn.
        extra = []
        if strategy and strategy != compaction_mod.SUMMARISE and prediction_hook is not None:
            context = compaction_mod.CompactionContext(
                summary=summary, messages=messages, tail=tail,
                predict_files=lambda ctx: prediction_hook(strategy, ctx),
                predict_messages=lambda ctx: prediction_hook(strategy, ctx),
            )
            try:
                extra = compaction_mod.build_extra_messages(strategy, context)
            except Exception as exc:  # noqa: BLE001 - never break a rollover
                console.note(
                    f"Could not apply compaction strategy {strategy!r}: {exc}. "
                    f"Keeping the summary alone.", "warn")
                extra = []
        if not use_summary and not extra:
            # No session hook supplied (e.g. a direct maybe_compact() call):
            # still leave the model a deterministic pointer at the log.
            extra = [continuous_memory_mod.checkpoint_message()]
        compacted.extend(dict(message) for message in extra)

        # The turn in flight has to survive the rollover. Compaction runs at the
        # *start* of a step, so ``messages`` normally ends with the user message
        # this step is meant to answer, or with the tool result the model is
        # waiting on. Replacing the transcript with just (system, summary)
        # therefore dropped the user's instruction on the floor: the model
        # answered the summary -- "Understood. What would you like me to do?" --
        # and the typed line never reached the new segment, the recorder or a
        # later restore (it survived only inside the *closed* segment, which no
        # recorder record points at any more). ``tail`` was computed before the
        # summary call so the opening note could already promise this.

        # In plan mode, re-inject the running plan + current goal so a
        # compaction (which would otherwise drop them) keeps the model
        # working against the goal it is still trying to finish. The hook is
        # wired in only when the caller runs under plan mode; otherwise
        # compaction degrades to a plain summary. It is also handed the tail so
        # it can restate the *real* instruction rather than the summary text.
        pre_plan_count = len(compacted)
        if plan_hook is not None:
            plan_hook(compacted, tail)
        plan_added = max(len(compacted) - pre_plan_count, 0)

        # ... and only then the live turn, so the user's actual instruction
        # reads as the most recent thing the model has to act on.
        compacted.extend(tail)

        if event_log is not None:
            try:
                sources = []
                if system_content:
                    sources.append("system")
                sources.extend(["preserved"] * len(preserve or ()))
                if use_summary:
                    sources.append("compaction_summary")
                if not use_summary:
                    # No-summary rollovers carry their deterministic checkpoint
                    # in ``extra`` (see the fallback above), so it must not be
                    # counted twice ahead of ``extra``.
                    extra_source = "compaction_checkpoint"
                elif strategy == compaction_mod.PREDICT_FILES:
                    extra_source = "compaction_predicted_files"
                elif strategy == compaction_mod.PREDICT_MESSAGES:
                    extra_source = "compaction_predicted_messages"
                else:
                    extra_source = "compaction_extra"
                sources.extend([extra_source] * len(extra))
                sources.extend(["plan"] * plan_added)
                sources.extend(["kept_tail"] * len(tail))
                if len(sources) != len(compacted):
                    # Keep provenance aligned with the actual compacted list.
                    sources = (sources + ["unknown"] * len(compacted))[
                        :len(compacted)]
                message_hashes = event_log.record_messages(compacted)
                event_log.emit(
                    "compaction",
                    old_segment=history_index,
                    new_segment=history_index + 1,
                    strategy=strategy,
                    reason=reason,
                    old_message_count=len(messages),
                    new_message_count=len(compacted),
                    summary_sha256=(event_log.put_blob(summary)
                                    if use_summary else None),
                    summary_chars=len(summary),
                    preserved_count=len(preserve or ()),
                    extra_count=len(extra),
                    plan_message_count=plan_added,
                    kept_tail_count=len(tail),
                    message_hashes=message_hashes,
                    message_sources=sources,
                )
            except Exception:
                pass

        # What the user is shown has to answer the three questions a rollover
        # raises: *what* was folded away (the summary itself), *how much* (the
        # closing segment's message count, and what the new one starts with),
        # and *where it went* (which segment file was closed and which was
        # started).
        if use_summary:
            console.note(f"Summary preview: {utils.oneline(summary, 120)}", "warn")
            kept = (f"summary + {plural(len(tail), 'kept message')}" if tail
                    else "summary only")
        else:
            console.note(
                "Continuous memory checkpoint: older entries stay in the log "
                "and can be read with memory_search / memory_read.", "warn")
            kept = (f"checkpoint + {plural(len(tail), 'kept message')}" if tail
                    else "checkpoint only")
        # Phrased as "old segment -> new segment" rather than "N messages -> M
        # messages": the replacement can be *longer* than what it replaced (a
        # system prompt, the summary and the kept turn), and a bare pair of
        # counts that sometimes grows reads like a bug.
        if use_summary:
            console.note(
                f"Compacted history_{history_index}.json "
                f"({plural(len(messages), 'message')}) into a summary; "
                f"history_{history_index + 1}.json now starts with "
                f"{plural(len(compacted), 'message')} ({kept}).", "warn")
        else:
            console.note(
                f"Paged history_{history_index}.json "
                f"({plural(len(messages), 'message')}) to continuous memory; "
                f"history_{history_index + 1}.json now starts with "
                f"{plural(len(compacted), 'message')} ({kept}).", "warn")
        # A new segment (history_index + 1) is started on compaction: the
        # compacted messages are its snapshot, and every later turn appends
        # to it. The caller records a single high-level 'summary' turn for
        # this index so the recorder stays flat across the rollover.
        return compacted, True, history_index + 1
    except Exception as e:
        console.note(
            f"Failed to compact history: {e}. Keeping all "
            f"{plural(len(messages), 'message')} unchanged.", "error")

    return messages, False, history_index


# ---------------------------------------------------------------------------
# the agent session
# ---------------------------------------------------------------------------

#: How many times a truncated (``finish_reason == "length"``) reply may be
#: nudged to continue before the session gives up. Bounded on purpose: a model
#: that only ever rambles must still terminate.
TRUNCATED_RETRY_LIMIT = 3

#: Escalating continuation requests for truncated replies. The first is the
#: original nudge; later ones ask for a shorter answer explicitly. A thinking
#: model can otherwise burn every retry on the same long chain of thought.
TRUNCATED_RETRY_NUDGES = (
    "Your previous reply was cut off by the output-token limit before you "
    "produced any answer or tool call. Continue from where you stopped: either "
    "call a tool or give the final answer, and keep your reasoning shorter than "
    "the budget allows.",
    "You hit the output-token limit again. Please be more precise in your "
    "response and thinking: give only the next tool call (or a short final "
    "answer), and do not repeat analysis you have already done.",
    "Final retry: respond with exactly one tool call and no explanation. If the "
    "task is complete, reply DONE.",
)

#: A text-only reply only counts as finished when it carries an explicit marker.
#: "I will complete X" is not enough; the nudge asks the model to say DONE.
_COMPLETION_MARKER_RE = re.compile(
    r"(?i)\b(done|complete|completed|finished)\b")
_NEGATED_COMPLETION_RE = re.compile(
    r"(?i)\b(?:not|never|haven't|hasn't|isn't|aren't|wasn't|weren't)\s+"
    r"(?:done|complete|completed|finished)\b")

TEXT_ONLY_NUDGE = (
    "You stopped without a tool call. If the task is not complete, continue "
    "with the next tool call now. If it is complete, reply DONE.")


def _looks_complete(text):
    """Whether a text-only reply explicitly claims completion."""
    text = str(text or "")
    if not _COMPLETION_MARKER_RE.search(text):
        return False
    return not _NEGATED_COMPLETION_RE.search(text)



def print_no_session_farewell(console, model=None, started_at=None):
    """Print the good-bye mark/box when an interactive startup is cancelled."""
    from . import __version__ as version

    elapsed = max(time.monotonic() - (started_at or time.monotonic()), 0.0)
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    duration = (f"{hours}h {minutes:02d}m" if hours
                else f"{minutes}m {seconds:02d}s")
    rows = [
        ("model", model or "(auto)"),
        ("session", "not started"),
        ("duration", duration),
        ("resume", "mini-code"),
    ]
    console.farewell(
        version, rows, sign_off="No session was started. Goodbye!")


def build_console(args):
    """Return ``(console, tui_mode)`` for these args."""
    mode = tui_mod.tui_mode(getattr(args, "tui", "auto"))
    use_tui = (mode == "on"
               or (mode == "auto" and tui_mod.TuiConsole.supported()))
    return (tui_mod.TuiConsole() if use_tui else ui.console), mode


def _stamp_message(message):
    """Record when a message entered the transcript.

    Persisted with the message, so a resumed session (and any client reading
    the exported transcript, e.g. MoonOceans Agent over SSH) can show when each turn
    happened. Never sent to the model: ``utils`` drops it when building the
    request payload.
    """
    if isinstance(message, dict) and "created_at" not in message:
        message["created_at"] = time.time()
    return message


class AgentSession:
    """A single interactive agent session.

    The whole loop used to live in one ~300 line ``main()``. Splitting it into
    small, named methods keeps each step (read input -> call the LLM -> run tool
    calls -> persist) easy to follow and gives the interesting bits somewhere to
    be unit-tested.
    """

    EXIT_COMMANDS = {"quit", "exit", "/quit", "/exit", "exit()", "quit()"}
    CLEAR_COMMANDS = {"clear", "/clear"}

    def __init__(self, args, console=None, background_mode = False,
                 settings=None, defer_model=False):
        self.args = args
        self.settings = settings or settings_mod.Settings.from_args(args)
        if settings is None:
            self.settings.apply_to_args(args)
        self.allowed_dir = os.path.abspath(args.allowed_dir)
        self.full_file_access = bool(getattr(args, "full_file_access", False))
        self.cache_dir = (args.cache_dir if args.cache_dir
                          else persistence_mod.DEFAULT_CACHE_LOCATION)

        # Mint the session id eagerly: the startup banner is printed *before* the
        # resume offer is answered, so it must be able to name the session that
        # early. start_new_session() reuses this id; a successful restore
        # overwrites it, which is why the "[<id>]" line (printed after
        # start_session) can differ from the id in the banner.
        self.unique_id = generate_unique_id()
        self.session_dir = os.path.join(self.cache_dir, self.unique_id)
        self.started_at = time.monotonic()
        # Session-scoped permission exceptions granted by protocol "always"
        # responses. Never persisted and never turned into global sudo mode.
        self.session_allowed_tools = set()
        self.tool_provider_errors = []

        self.tui_mode = tui_mod.tui_mode(getattr(args, "tui", "auto"))
        if console is None:
            console, _mode = build_console(args)
        self.console = console
        display_mode = getattr(args, "display_mode", None)
        if display_mode not in ("normal", "verbose", "collapsed"):
            display_mode = ("verbose" if getattr(args, "verbose", False)
                            else "normal")
        self.display_mode = display_mode
        args.display_mode = display_mode
        args.verbose = display_mode == "verbose"
        self.console.display_mode = display_mode
        self.console.verbose = display_mode == "verbose"

        # LLM / server configuration.
        self.server_url = f"{args.url}"
        self.api_key = args.api_key if args.api_key else os.environ.get("MINI_CODE_API_KEY", "")
        # Startup construction may defer model resolution until the session
        # decision, so no settings/model probe output precedes the resume offer.
        self.model = (args.model if defer_model
                      else self._resolve_model(args))
        # A higher reply budget is the CLI default; an explicit --max-tokens
        # always wins, and a small-window model gets at most half its window.
        # With deferred settings/model resolution this is filled in after the
        # session decision, so a saved --max-tokens value is not shadowed.
        if not defer_model and getattr(args, "max_tokens", None) is None:
            args.max_tokens = default_max_output_tokens(self.model)
        self.settings.capture_from_args(args)
        if self.settings.api_key or self.settings.api_key_env:
            # The model may have been detected from the server, so associate
            # the active key with the model actually in use.
            self.settings.remember_key()

        # Background task registry. It is independent of the foreground loop;
        # tools and /background read snapshots from it.
        self.background_tasks = background_mod.BackgroundTaskManager(
            os.path.join(self.session_dir, "background"))

        # What the foreground loop is doing *right now* (or last did), for
        # /background. The loop is synchronous, so this is most useful when
        # read between steps; it is updated at every blocking boundary.
        self._activity_label = None
        self._activity_started = None
        self._last_activity = None
        self.dynamic_todo_tracking = bool(
            getattr(args, "dynamic_todo_tracking", False))
        self.todo_store = None
        # Continuous-memory log/cursor (initialized lazily once a session
        # directory and the compaction strategy are known).
        self._memory_log = None
        self._memory_cursor = 0

        self._register_tools(args)

        # report_path is set on a *sub-agent child* session (by
        # SubAgent._build_child_args)
        self.report_path = getattr(args, "report_path", None)

        # Messages that must survive a compaction verbatim but are not part of
        # the system prompt (currently the --agent-md preamble, which is a user
        # turn). maybe_compact re-inserts them after the system prompt.
        self._persistent_messages = []

        # Feature strategies. A --plan-strategy implies plan mode (asking for a
        # planning strategy without planning would otherwise silently do
        # nothing), while the plain --plan flag keeps the original strategy.
        requested_plan_strategy = getattr(self.args, "plan_strategy", None)
        self.plan_strategy = requested_plan_strategy or planning.DEFAULT_PLAN_STRATEGY
        if self.plan_strategy not in planning.PLAN_STRATEGIES:
            self.console.note(
                f"Unknown plan strategy {self.plan_strategy!r}; using "
                f"{planning.DEFAULT_PLAN_STRATEGY}.", "warn")
            self.plan_strategy = planning.DEFAULT_PLAN_STRATEGY
        self.plan_mode = (bool(getattr(self.args, "plan", False))
                          or requested_plan_strategy is not None)
        self.allow_nudge = bool(getattr(self.args, "allow_nudge", False))
        try:
            self.nudge_limit = max(0, int(getattr(self.args, "nudge_limit", 1)))
        except (TypeError, ValueError):
            self.nudge_limit = 1
        if self.allow_nudge and not self.plan_mode:
            self.console.note(
                "--allow-nudge only applies in plan mode; ignoring it.", "warn")
        self._text_only_nudges = 0
        self.strict_verify = bool(getattr(self.args, "strict_verify", False))
        self.runtime_strategy = recovery.normalise(
            getattr(self.args, "runtime_strategy",
                    recovery.DEFAULT_RUNTIME_STRATEGY))
        self._reset_runtime_recovery()
        self._runtime_prompts_this_turn = 0
        self._runtime_pending_prompt = None
        self._runtime_pending_replan = False
        self._last_tool_result_text = ""
        self._turn_goal = ""
        # Persisted-clipping memory for --prompt-cut-mode stable: id(message)
        # -> exact content sent for that message. Keeping it per session lets
        # later requests extend the prompt without rewriting earlier tokens.
        self._prompt_cut_state = {}
        # Size and shape of the most recent cut request, for protocol state,
        # /context and the event log. None while prompt cutting is off.
        self._last_prompt_cut = None
        self._pending_images = []

        self.scratchpad = bool(getattr(self.args, "scratchpad", False))
        self.tui = (self.tui_mode != "off"
                    and isinstance(self.console, tui_mod.TuiConsole))
        self.restored_session = False
        self.compaction_strategy = getattr(
            self.args, "compaction_strategy",
            compaction_mod.DEFAULT_COMPACTION_STRATEGY)
        if not compaction_mod.is_strategy(self.compaction_strategy):
            self.console.note(
                f"Unknown compaction strategy {self.compaction_strategy!r}; using "
                f"{compaction_mod.DEFAULT_COMPACTION_STRATEGY}.", "warn")
            self.compaction_strategy = compaction_mod.DEFAULT_COMPACTION_STRATEGY

        # The good-bye box is printed once, from shutdown(). Several exits
        # funnel through there (quit, exit, EOF, a /quit command) and a repeated
        # box would read like a second session had ended.
        self._farewell_shown = False
        # False until start_new_session/restore_previous_session has produced
        # a real session. shutdown() must not try to persist an unstarted one.
        self._session_started = False

        # Append-only event log + content-addressed blobs (training/audit data).
        # Created once the session directory is chosen; never required for the
        # loop to work (write failures are swallowed by EventLog).
        self.event_log = None
        self._event_log_ready = False
        self._suppress_message_events = False
        self._last_llm_request_id = None

        # Token accounting. ``token_stats`` covers the *current history
        # segment* and is reset when compaction rolls over to a new one;
        # ``total_usage`` is the whole-session accumulator and never decreases.
        # Keeping the two apart is what lets usage survive a compaction.
        self.token_stats = empty_usage()
        self.total_usage = empty_usage()
        self._truncated_retries = 0

        # Compaction budget. History is compacted when the *projected input size*
        # of the next request would not leave room for the reply inside the
        # model's context window -- not when the message count crosses a
        # threshold, because it is tokens that make a request fail. Resolving it
        # once, here, means every step (and the console) agrees on one number.
        self.compaction_budget = compaction_budget(
            model=self.model,
            explicit_limit=getattr(args, "max_context_tokens", None),
            max_output_tokens=getattr(args, "max_tokens", None),
        )
        # How large the last request's prompt was, per the server's own count,
        # and how many messages that request held. Together these let
        # project_input_tokens() track the growing transcript instead of
        # re-estimating from characters every step (see _note_prompt_size).
        self.last_prompt_tokens = 0
        self.last_prompt_message_count = 0

        self.background_mode = background_mode

        self.restore_session = getattr(self.args, "restore_session", None) #specific session
        # --load-last-session is an explicit *instruction* to continue the session
        # recorded in --allowed-dir/.mini, so it resumes without the interactive
        # offer (a piped/non-TTY stdin would otherwise answer that offer with EOF
        # and exit without doing anything). --restore-session still wins.
        self.load_last_session = bool(getattr(self.args, "load_last_session", False))

    def start_session(self):
        """Restore a previous session when there is one, else start fresh.

        A *background* session (a sub-agent's, see ``background_mode``) short
        circuits the detection entirely: it neither consults the ``.mini`` resume
        pointer nor offers the interactive resume prompt, so it always begins a
        fresh isolated session. That is what makes delegation safe to run
        unattended -- there is a single place that decides this.

        All three ways in (``--restore-session``, ``--load-last-session`` and the
        interactive offer) go through :meth:`_try_restore`, which reports *why* a
        restore was refused and then leaves the session clean for
        :meth:`start_new_session`. A refused restore therefore never silently
        reuses the old folder.
        """
        if self.background_mode and not self.restore_session:
            self.start_new_session()
            return

        if self.restore_session:
            if self._try_restore(resolve_session_dir(self.restore_session, self.cache_dir)):
                return
        elif not self.background_mode:
            # Resolving or offering the resume must never stop the CLI from
            # starting: any hiccup there is reported and we start fresh.
            try:
                detected = find_last_session_dir(self.allowed_dir)
                if detected and self._resume_previous(detected):
                    return
            except Exception as e:
                self.console.note(f"Could not resume the previous session: {e}", "warn")
        self.start_new_session()

    def _try_restore(self, restore_directory):
        """Restore a session in place, returning whether it worked.

        A failed restore is not fatal: the caller falls back to a fresh session,
        so a folder this version cannot read (or a typo'd path) never blocks the
        CLI from starting. It is not silent either -- the reason is noted by
        :meth:`restore_previous_session` and the fallback is announced here,
        because a user who asked to continue a conversation needs to know that
        they are not looking at it.
        """
        try:
            if self.restore_previous_session(restore_directory):
                ask = (settings_mod.interactive_startup(self.args)
                       and not self.background_mode)
                self._adopt_settings(settings_mod.resolve_for_startup(
                    self.args, self.console, source_dir=restore_directory,
                    new_session=False, ask=ask))
                return True
        except Exception as e:
            self.console.note(
                f"Could not restore {restore_directory}: {e}", "error")
            self._fail_restore()
        self.console.note(
            f"Starting a fresh session instead of restoring {restore_directory}.",
            "warn")
        return False

    def _resume_previous(self, detected):
        """Continue the detected session if the user wants to; True if restored.

        ``--load-last-session`` makes that explicit, so it continues without
        asking (a piped/non-TTY stdin would otherwise answer the offer with EOF
        and exit without doing anything). Otherwise the interactive offer
        decides, and "exit" leaves the CLI without starting a session.
        """
        if self.load_last_session:
            self.console.note("Continuing the last session (--load-last-session).", "warn")
            return self._try_restore(resolve_session_dir(detected, self.cache_dir))

        answer = self.show_resume_choice()
        if answer == "exit":
            # This exit happens before a session exists, so it cannot use
            # shutdown() (which persists an empty session). Print the same
            # good-bye mark/box directly instead.
            if self.tui_active:
                self.console.stop_tui()
            self.console.note("User chose to exit! Exiting.", "warn")
            self._farewell_no_session()
            raise SystemExit("")
        if answer != "resume":
            self.console.note("Will start with new session!", "warn")
            return False
        self.console.note("Resuming the session.", "warn")
        return self._try_restore(resolve_session_dir(detected, self.cache_dir))

    def start_new_session(self):
        """Start a fresh session under ``self.unique_id``.

        The id is normally minted in ``__init__`` (see there) and simply reused
        here; it is re-minted only when it is missing, which is what happens
        after a failed restore has cleared it.

        The complete on-disk set is written straight away -- the segment, the
        recorder and the (all-zero) usage files -- so a session this version
        creates always satisfies the restore contract even if the process dies
        before the first quit. A restorable session needs the recorder and the
        segment it names; the usage files are optional, and writing them here
        keeps the folder self-describing rather than half-populated.
        """
        self.unique_id = self.unique_id or generate_unique_id()
        self.session_dir = os.path.join(self.cache_dir, self.unique_id)
        self.restored_session = False
        # A new session starts from defaults (plus CLI/environment), not from
        # the previous session in this folder. The previous API-key archive is
        # the one thing retained; selecting a model can load its stored key.
        source = None
        if not self.background_mode:
            try:
                source = find_last_session_dir(self.allowed_dir)
            except Exception as e:
                self.console.note(
                    f"Could not load previous API keys: {e}", "warn")
        ask = (settings_mod.interactive_startup(self.args)
               and not self.background_mode)
        self._adopt_settings(settings_mod.resolve_for_startup(
            self.args, self.console, source_dir=source, new_session=True,
            ask=ask, keep_saved_values=False))

        self.plan_manager = plan_utils.PlanManager(
            self.session_dir, enabled=self.plan_mode)
        self.background_tasks.set_log_dir(
            os.path.join(self.session_dir, "background"))
        self._prepare_agent_files()
        self._save_settings()

        self.history_index = 0
        self.summary = []

        self.messages = self._build_initial_messages()
        self._memory_log = None
        self._memory_cursor = 0
        self._memory_sync()

        save_history(self.messages, self.cache_dir, self.unique_id, self.history_index)
        save_summary(self.summary, self.cache_dir, self.unique_id)
        save_usage_segment(self.token_stats, self.cache_dir, self.unique_id,
                           self.history_index)
        save_total_usage(self.total_usage, self.cache_dir, self.unique_id)

        # Record this session in --allowed-dir/.mini so a later
        # --load-last-session (or the interactive resume offer) can find it.
        self._save_last_session_pointer()
        self.event_log = event_log_mod.EventLog(
            self.session_dir, secrets=[self.api_key])
        self._emit_session_start(restored=False)
        write_session_info(self)
        self._session_started = True


    def restore_previous_session(self, restore_directory):
        """Restore a session from ``restore_directory``, strictly, or refuse it.

        A restorable folder is exactly what this version writes: a
        ``summary_history.json`` recorder whose records name where each turn
        lives, plus a readable ``history_{n}.json`` for the segment the *last*
        record points at. Nothing else is accepted, and each refusal says which
        part was wrong:

          * the directory does not exist              -> refuse;
          * no recorder (or not a JSON list)          -> refuse;
          * a recorder that does not validate         -> refuse (``_validate_records``);
          * the named segment missing/empty/garbled   -> refuse.

        There is deliberately no "rebuild the recorder from the transcript" path
        and no single-file ``history.json`` fallback: both had to *invent* turn
        boundaries, which made a rebuilt session behave differently under
        ``/reset`` than a recorded one -- and only sessions this version wrote
        are being restored.

        Order matters, and it is recorder-first. The recorder says which segment
        the user was really looking at, and the messages are loaded from *that*
        one, so a ``/reset`` that rewound onto an older segment is not undone by
        a stale higher segment left on disk. The loaded index becomes
        ``history_index`` -- the segment later saves append to -- and only then
        are the usage totals restored (they are looked up by that index).

        Failure is atomic: :meth:`_fail_restore` clears everything a restore
        touches, so the caller's fallback is a clean fresh session that never
        half-adopts this folder or reuses its id.
        """
        prefix = f"Cannot restore {restore_directory}"
        if not restore_directory or not os.path.isdir(restore_directory):
            self.console.note(f"{prefix}: no such session directory.", "error")
            return self._fail_restore()

        saved_summary = load_summary_from_dir(restore_directory)
        if saved_summary is None:
            self.console.note(
                f"{prefix}: it has no readable summary_history.json "
                "(the recorder every restorable session has).", "error")
            return self._fail_restore()
        try:
            records = self._validate_records(saved_summary)
        except ValueError as e:
            self.console.note(f"{prefix}: {e}.", "error")
            return self._fail_restore()

        # A recorder with no turns is a session that quit before finishing one:
        # it is restorable, on the segment it started on.
        preferred = records[-1]["history_file"] if records else 0
        restored, loaded_index = load_history_with_index(restore_directory, preferred)
        if restored is None:
            self.console.note(
                f"{prefix}: history_{preferred}.json is missing, empty or "
                "unreadable.", "error")
            return self._fail_restore()

        try:
            self.unique_id = os.path.basename(os.path.normpath(restore_directory))
            self.session_dir = restore_directory
            self.plan_manager = plan_utils.PlanManager(
                self.session_dir, enabled=self.plan_mode)
            self.background_tasks.set_log_dir(
                os.path.join(self.session_dir, "background"))
            if self.dynamic_todo_tracking:
                # Rebind the todo tools to the restored session's store.
                self._register_tools(self.args)
            self._prepare_agent_files()
            self.messages = restored
            self._prompt_cut_state = {}
            self._last_prompt_cut = None
            self._memory_log = None
            self._memory_cursor = 0
            self.summary = records
            self.history_index = int(loaded_index)
            if self._repair_dangling_tool_calls():
                try:
                    save_history(self.messages, self.cache_dir,
                                 self.unique_id, self.history_index)
                except Exception:
                    pass
            # Baseline the continuous-memory log while the transcript still
            # matches the restored history, so the first new message after a
            # restore is logged instead of skipped by a lazy baseline.
            self._memory_sync()
            # A restored transcript may already contain an --agent-md user turn,
            # but the *content* is not stored anywhere else: reload the file (if
            # it is still configured) so a later compaction can re-inject it
            # verbatim instead of summarising it away.
            self._persistent_messages = []
            agent_md = getattr(self.args, "agent_md", None)
            if agent_md and os.path.isfile(agent_md):
                try:
                    with open(agent_md, "r", encoding="utf-8") as handle:
                        self._persistent_messages = [
                            {"role": "user", "content": handle.read()}]
                except OSError:
                    self._persistent_messages = []
            # No prompt has been sent in *this* process yet, so any remembered
            # size would be stale: start from a plain estimate of the restored
            # transcript (which is what project_input_tokens falls back to).
            self.last_prompt_tokens = 0
            self.last_prompt_message_count = 0
            self._restore_usage_if_available(restore_directory)
            self.restored_session = True
            self._session_started = True
            self.event_log = event_log_mod.EventLog(
                self.session_dir, secrets=[self.api_key])
            self._emit_session_start(restored=True)

            # Continuing a session in place makes it the latest one again: keep
            # the pointer aimed at it so a later --load-last-session finds the
            # conversation the user is actually working in.
            self._save_last_session_pointer()
            write_session_info(self)
            return True
        except Exception as e:
            self.console.note(f"{prefix}: {e}", "error")
            return self._fail_restore()

    def _fail_restore(self):
        """Clear every field a restore may have touched; always returns ``False``.

        A restore is all-or-nothing. Dropping ``unique_id`` is what guarantees
        the fallback really is a *fresh* session: ``start_new_session`` re-mints
        the id when it is missing, so a refused restore can never append to (or
        overwrite) the folder it just declined to adopt.
        """
        self.unique_id = None
        self.session_dir = None
        self._session_started = False
        self.plan_manager = None
        self.messages = []
        self.summary = []
        self.history_index = 0
        self.token_stats = empty_usage()
        self.total_usage = empty_usage()
        self.last_prompt_tokens = 0
        self.last_prompt_message_count = 0
        self._persistent_messages = []
        self._prompt_cut_state = {}
        self._memory_log = None
        self._memory_cursor = 0
        self._last_prompt_cut = None
        self.restored_session = False
        self.event_log = None
        self._event_log_ready = False
        self._suppress_message_events = False
        return False

    def _resolve_model(self, args):
        """Pick the model id: the one the user named, else the server's default.

        The ``/v1/models`` probe is *lazy*: it only runs when ``--model`` was not
        given, so a normal run with an explicit model makes no extra request and
        cannot be delayed by an unreachable server. It is also exception-safe --
        a failed probe warns once and falls back to ``args.model`` (possibly
        None) instead of killing the session. It used to be a bare ``except:``
        around an unconditional probe, which swallowed KeyboardInterrupt and
        turned every construction into a network round-trip.
        """
        if args.model:
            return args.model
        try:
            detected = utils.determine_vllm_model(
                self.server_url, api_key=self.api_key or None,
                timeout=getattr(args, "llm_timeout", DEFAULT_HTTP_TIMEOUT))
        except Exception as e:
            self.console.note(
                f"Could not detect a model served at {self.server_url} ({e}); "
                f"falling back to --model.", "warn")
            return args.model
        if detected:
            self.console.note(f"Using the model served at {self.server_url}: {detected}", "info")
        return detected or args.model

    def _register_tools(self, args):
        """Wire up which tools the LLM may call, and register the opt-in ones.

        Base tools depend on --enable-shell (the shell tool is withheld unless
        shell is explicitly on). Then two opt-in features each add their own
        sandbox-safe tools:

          * Sub-agents (--enable-subagents): every registered sub-agent becomes
            an extra tool. Its tools_dict entry has ``function=None`` so
            _run_one_tool_call knows to *delegate* to a nested session rather
            than call a real function. A child session never sets
            enable_subagents, so sub-agents cannot recursively spawn sub-agents.
          * Skills (--skills): the .mini directory (inside --allowed-dir) exposes
            list/read/create/run_skill tools. They are sandbox-safe -- names are
            validated as single path segments and resolved under .mini, so they
            never accept an arbitrary path from the model and are usable even
            without --enable-shell.
        """
        from . import tool_registry as registry_mod
        forbidden = None if args.enable_shell else tools.shell_tools
        # A sub-agent narrows the nested session by setting ``allowed_tools``
        # on its child args. It must be applied to BOTH the schemas offered to
        # the model and the dispatch table: filtering only the system-prompt
        # text (as this used to) left every base tool callable.
        allowed_tools = getattr(args, "allowed_tools", None)
        registry = registry_mod.ToolRegistry()
        registry.add_functions(tools.util_get_tools_dict(), source="builtin")

        self.enable_subagents = bool(getattr(args, "enable_subagents", False))
        self.subagents_registry = subagents.get_registry() if self.enable_subagents else {}

        self.enable_skills = bool(getattr(args, "enable_skills", False))
        if self.enable_skills:
            # list/create/run_skill + the scoped read/write_skill_file tools.
            registry.add_functions(
                skills.get_skills_tools_dict(self.allowed_dir), source="skills")
            registry.add_functions(
                skills.get_skills_file_tools_dict(self.allowed_dir),
                source="skills")

        # Background tasks are opt-in: --background (or --all) plus shell
        # execution or sub-agents. A background session (a sub-agent child)
        # never gets its own task list.
        self.enable_background = (
            bool(getattr(args, "background", False))
            and not getattr(self, "background_mode", False)
            and (shell_execution_enabled(args) or self.enable_subagents))
        if self.enable_background:
            registry.add_functions(
                background_mod.background_tools_dict(
                    self.background_tasks, self._run_background_subagent),
                source="background")

        # Structured dynamic todo tracking is orthogonal to plan mode, shell
        # and the scratchpad. Its store lives in the session cache, not the
        # worktree.
        self.dynamic_todo_tracking = bool(
            getattr(args, "dynamic_todo_tracking", False))
        if self.dynamic_todo_tracking:
            expected = os.path.join(self.session_dir, todos_mod.TODO_FILENAME)
            if self.todo_store is None or self.todo_store.path != expected:
                self.todo_store = todos_mod.TodoStore(self.session_dir)
            todo_functions = todos_mod.todo_functions(self.todo_store)
            registry.add_functions(todo_functions, source="todos")
        else:
            self.todo_store = None

        # Continuous memory exposes read-only retrieval tools whenever the
        # ``continuous_memory`` compaction strategy is selected. Registering
        # them from turn 0 keeps the tool-schema prefix stable across rollovers.
        if getattr(self, "compaction_strategy",
                   getattr(args, "compaction_strategy",
                           compaction_mod.DEFAULT_COMPACTION_STRATEGY)) == \
                compaction_mod.CONTINUOUS_MEMORY:
            memory_functions = continuous_memory_mod.memory_functions(
                self._memory_tool_store)
            registry.add_functions(memory_functions, source="continuous_memory")

        # Register sub-agents as normal registry tools so allowed/forbidden
        # filtering applies uniformly (no separate schema bypass).
        for sa in self.subagents_registry.values():
            schema = sa.tool_schema().get("function", {}).get("parameters")
            try:
                registry.register_object(
                    sa.name, sa.description, parameters=schema,
                    source="subagent", subagent=True)
            except ValueError as exc:
                registry.errors.append(str(exc))
                self.console.note(f"Sub-agent tool: {exc}", "warn")

        # External tool providers (--tools-dir / MINI_CODE_TOOLS_DIR).
        self.tool_provider_errors = registry_mod.load_external_tools(
            registry, args, console=self.console)
        self.tool_registry = registry

        self.tools_dict, self.llm_tools = registry.materialize(
            allowed_tools=allowed_tools, forbidden_tools=forbidden)


    def _prepare_agent_files(self):
        """Create the opt-in agent-owned files under ``--allowed-dir/.mini``.

        Called for a fresh *and* a restored session so the promise in the
        system prompt is true from the first turn: the agent can read/write the
        scratch-pad and the open-plan document with ordinary file tools.
        Best-effort -- a read-only allowed dir must not stop the CLI.
        """
        if self.scratchpad:
            path = agent_files.ensure_scratchpad(self.allowed_dir)
            self.console.note(f"Scratch-pad: {path}", "info")
        if self.plan_mode and self.plan_strategy == planning.OPEN_PLAN:
            path = agent_files.ensure_open_plan(self.allowed_dir)
            self.console.note(f"Open-plan document: {path}", "info")

    def _render_system_prompt(self):
        """Return the effective system prompt for the current settings.

        A user-supplied ``--system-prompt`` is never regenerated. Everything
        else (the tool list, plan/skills/scratchpad blocks) is built from the
        live session state, so a settings change can rebuild it deliberately.
        """
        if self.args.system_prompt:
            return self.args.system_prompt
        scratch_path = (agent_files.scratchpad_path(self.allowed_dir)
                        if self.scratchpad else None)
        open_plan_path = None
        if self.plan_mode and self.plan_strategy == planning.OPEN_PLAN:
            open_plan_path = agent_files.open_plan_path(self.allowed_dir)
        todo_path = (self.todo_store.path
                     if self.dynamic_todo_tracking and self.todo_store else None)
        return prompts.system_prompt(
            tools_dict=self.tools_dict, allowed_dir=self.allowed_dir,
            plan_mode=self.plan_mode,
            skills_dir=self.allowed_dir if self.enable_skills else None,
            session_dir=self.session_dir,
            scratchpad_path=scratch_path,
            scratchpad_dir=(agent_files.mini_dir(self.allowed_dir)
                            if self.scratchpad else None),
            open_plan_path=open_plan_path,
            todo_path=todo_path,
            continuous_memory=(getattr(
                self, "compaction_strategy",
                getattr(self.args, "compaction_strategy",
                        compaction_mod.DEFAULT_COMPACTION_STRATEGY))
                == compaction_mod.CONTINUOUS_MEMORY),
            full_file_access=bool(getattr(self, "full_file_access", False)),
        )

    def _build_initial_messages(self):
        """Assemble the system prompt and optional Agent.md into the first turns."""
        system_prompt = self._render_system_prompt()
        messages = [{"role": "system", "content": system_prompt}]
        self._persistent_messages = []

        if self.args.agent_md:
            self.console.note(f"AGENT.md '{self.args.agent_md}' specified.", "warn")
            if not os.path.isfile(self.args.agent_md):
                self.console.note(f"Error: The AGENT.md '{self.args.agent_md}' does not exist.", "error")
            else:
                with open(self.args.agent_md, "r", encoding="utf-8") as f:
                    agent_md_content = f.read()
                self.console.note(f"AGENT.md '{self.args.agent_md}' loaded.", "ok")
                # Append Agent.md as a user turn, right after the system prompt.
                # It is also recorded in ``_persistent_messages`` so a history
                # compaction re-injects it verbatim instead of summarising it
                # away (it is not part of the system prompt, so the default
                # compaction would otherwise drop it).
                agent_md_message = {"role": "user", "content": agent_md_content}
                messages.insert(1, agent_md_message)
                self._persistent_messages = [agent_md_message]

        return messages

    def _restore_usage_if_available(self, restore_directory):
        """Restore the per-segment and whole-session token totals.

        ``token_stats`` comes from the segment we restored onto
        (``usage_{history_index}.json``) and ``total_usage`` from
        ``total_usage.json`` (reconstructed from the segment files when it is
        missing), so the running totals stay continuous across a restore *and*
        across the compaction that may have happened before it. Usage is
        optional -- a folder that has no usage files at all still restores, with
        zeros -- and any problem there leaves the totals at zero rather than
        failing the restore.
        """
        segment = load_usage_segment(restore_directory, self.history_index)
        total = load_total_usage_from_dir(restore_directory)
        # A restored segment can never have cost more than the recorded total.
        for key in total:
            total[key] = max(total[key], segment[key])
        self.token_stats = segment
        self.total_usage = total

    def _record_usage(self, usage):
        """Bill one LLM call to both the current segment and the session total."""
        accumulate_usage(self.token_stats, usage)
        accumulate_usage(self.total_usage, usage)

    def _note_prompt_size(self, usage, message_count=None):
        """Remember how large the last request's prompt was.

        The server's reported ``prompt_tokens`` is exact, so it is worth far more
        than a characters/4 guess -- but it only describes the transcript as it
        was at that moment. Recording the message count alongside it is what lets
        :func:`tokens.project_input_tokens` keep using that number later in the
        turn: it adds an estimate for the messages appended since, instead of
        throwing the real count away and re-guessing the whole transcript.

        ``message_count`` defaults to the current transcript length. A call that
        reports nothing (many local servers) or fails leaves the previous
        estimate in place, which then simply ages into the heuristic path.
        """
        if not usage:
            return
        prompt_tokens = usage_int(usage, "prompt_tokens")
        if prompt_tokens <= 0:
            return
        if message_count is None:
            message_count = len(self.messages)
        self.last_prompt_tokens = prompt_tokens
        self.last_prompt_message_count = int(message_count)

    def _projected_input_tokens(self):
        """Best estimate of how large the next request's prompt will be."""
        return tokens_mod.project_input_tokens(
            self.messages, self.last_prompt_tokens, self.last_prompt_message_count)

    def _context_fraction(self):
        """How much of the model's context window the next request would fill.

        Returns a 0.0-1.0 fraction (clamped), or ``None`` when it cannot be
        computed. It divides the *same* projection the compaction trigger uses
        against the same window, so the bar the user sees and the moment
        compaction fires can never disagree -- a bar stuck at 20% while the
        transcript is compacted would be worse than no bar at all.

        Note this counts input only, i.e. it answers "how full is the window
        with what we are about to send", not "including the reply that is about
        to be written"; that reserve is what the compaction limit already
        accounts for.
        """
        window = self.compaction_budget.context_window
        if not window or window <= 0:
            return None
        try:
            used = self._projected_input_tokens()
        except Exception:
            # A display detail must never be able to break a turn.
            return None
        return min(max(used / float(window), 0.0), 1.0)

    def _context_badge(self):
        """The context-occupancy badge for the Assistant header ("" if unusable).

        The percentage is occupancy of the whole window (what the user asked
        for: "how much of the context is in use"), but the colour thresholds are
        derived from the compaction limit, so amber/red mean "compaction is
        near" -- i.e. they point at the point where something actually happens.
        With a fixed 60/85% of the window the red zone would be unreachable: the
        budget keeps a reserve plus a margin, so history is compacted at roughly
        84% of the window and never gets near 100%.
        """
        fraction = self._context_fraction()
        if fraction is None:
            return ""
        window = self.compaction_budget.context_window
        danger = min(max(self.compaction_budget.token_limit / float(window), 0.0), 1.0)
        return self.console.context_bar(fraction, warn=danger * 0.85, danger=danger)

    # -- foreground activity (for /background) -----------------------------

    def _begin_activity(self, label):
        self._activity_label = str(label)
        self._activity_started = time.monotonic()

    def _end_activity(self):
        if self._activity_label is None:
            return
        elapsed = max(time.monotonic() - (self._activity_started or time.monotonic()), 0.0)
        self._last_activity = (self._activity_label, elapsed)
        self._activity_label = None
        self._activity_started = None

    def _activity_summary(self):
        if self._activity_label:
            elapsed = max(time.monotonic() - (self._activity_started or time.monotonic()), 0.0)
            return f"{self._activity_label} ({elapsed:.1f}s)"
        if self._last_activity:
            label, elapsed = self._last_activity
            return f"waiting for your input (last: {label}, {elapsed:.1f}s)"
        return "waiting for your input"

    def _bill_compaction(self, segment_before):
        """Carry the compaction call's spend over into the session total.

        :func:`maybe_compact` is only handed the segment dict, so the tokens the
        summariser spent land there and nowhere else. The rollover that follows
        zeroes the segment counters, so without this the summarisation cost would
        silently vanish from the session total. Deltas are per key because
        :func:`accumulate_usage` only ever adds.
        """
        for key, before in segment_before.items():
            delta = self.token_stats.get(key, 0) - before
            if delta > 0:
                self.total_usage[key] = self.total_usage.get(key, 0) + delta

    @staticmethod
    def _validate_records(saved):
        """Validate a loaded recorder strictly; return a clean copy of its records.

        A ``summary_history.json`` is the *contract* the navigation layer runs
        on: ``/history <n>`` and ``/reset <n>`` index into the list positionally
        and every record says exactly where its turn lives on disk
        (``history_{n}.json`` at message ``index``). A malformed record
        therefore cannot be repaired without inventing a location, so this
        raises ``ValueError`` naming the offending record instead of normalising
        it -- the restore is then refused and the user starts a fresh session,
        which is honest. (The old lenient pass silently dropped junk entries,
        clamped negatives at 0 and renumbered turns ``1..N``; one dropped record
        shifted every later turn number and made a rewind land in the wrong
        place while still reporting success.)

        Requirements: a JSON list of objects, each with integer ``turn`` /
        ``history_file`` / ``index``, no negative ``history_file`` or ``index``,
        and ``turn == position + 1`` (turns run contiguously from 1). An empty
        list is valid -- a session that quit before finishing a turn.
        """
        if not isinstance(saved, list):
            raise ValueError("summary_history.json does not hold a list of turns")
        records = []
        for position, entry in enumerate(saved, start=1):
            if not isinstance(entry, dict):
                raise ValueError(f"record {position} is not a JSON object")
            for key in ("turn", "history_file", "index"):
                value = entry.get(key)
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ValueError(
                        f"record {position} has a non-integer {key} ({value!r})")
            if entry["turn"] != position:
                raise ValueError(
                    f"record {position} is numbered turn {entry['turn']} "
                    f"(turns must run 1..{len(saved)})")
            if entry["history_file"] < 0 or entry["index"] < 0:
                raise ValueError(
                    f"record {position} has a negative history_file/index")
            records.append({
                "turn": entry["turn"],
                "what": str(entry.get("what") or "?"),
                "history_file": entry["history_file"],
                "index": entry["index"],
            })
        return records

    def _record_turn(self, what, messages, history_index=None):
        """Append one entry to the high-level recorder.

        Each entry records the running turn number, a one-line *what* (assistant
        reply, tool call(s), or a history compaction summary) and exactly where
        the turn lives -- ``history_{history_index}.json`` at message ``index``.
        ``index`` points at the last message appended this step, i.e. the
        end-of-turn snapshot that replaying ``messages`` reconstructs, which is
        what lets :meth:`_reset_history` rewind to that exact state.
        """
        if history_index is None:
            history_index = self.history_index
        self.summary.append({
            "turn": len(self.summary) + 1,
            "what": what,
            "history_file": history_index,
            "index": max(len(messages) - 1, 0),
        })
        # The context bar lives in the header, which is otherwise set once at
        # startup. Refresh it after each recorded turn so it tracks the
        # transcript instead of freezing at the initial value.
        if self.tui_active:
            self.console.set_summary(self._tui_header_lines())

    def _show_history(self):
        """Print the high-level recorder as a numbered list of turns."""
        if not self.summary:
            self.console.note("No history has been recorded yet.", "warn")
            return
        rows = [(str(_safe_int(r.get("turn", i + 1), i + 1)),
                 str(r.get("what") or "?"),
                 f"history_{_safe_int(r.get('history_file'), 0)}.json"
                 f"#{_safe_int(r.get('index'), 0)}")
                for i, r in enumerate(self.summary) if isinstance(r, dict)]
        self.console.history_list(rows)

    def _resolve_turn_record(self, arg):
        """Resolve a turn selector to ``(position, record)``, or ``None``.

        One rule for both ``/history <n>`` and ``/reset <n>``: accept ``last``
        (case-insensitive) or a **positive** 1-based integer, and reject
        everything else with the same message -- ``0``, negatives, non-integers
        and out-of-range values. Previously ``/history`` computed
        ``summary[int(arg) - 1]`` without a lower bound, so ``/history 0``
        silently showed the *last* turn and ``/history -2`` the third-to-last,
        while ``/reset`` rejected exactly those inputs: the same user mistake got
        two different (and one silently wrong) answers.
        """
        count = len(self.summary)
        if not count:
            self.console.note("No history has been recorded yet.", "warn")
            return None
        text = (arg or "").strip().lower()
        if text in ("last", ""):
            return count - 1, self.summary[-1]
        try:
            position = int(text) - 1
        except (TypeError, ValueError):
            position = -1
        if not 0 <= position < count:
            self.console.note(
                f"No such turn {arg!r} (have 1..{count}, or 'last').", "error")
            return None
        return position, self.summary[position]

    def _inspect_history(self, arg):
        """Print the full messages recorded for a single turn."""
        resolved = self._resolve_turn_record(arg)
        if resolved is None:
            return
        _, record = resolved
        messages = self._segment_upto(record)
        if messages is None:
            return
        self.console.history_detail(record, messages, total=len(self.summary))

    def _load_segment(self, history_index):
        """Load ``history_{history_index}.json`` as a message list, or ``None``.

        Never raises and never trusts the argument: an out-of-range, negative or
        non-integer index, a missing file, unreadable JSON or a payload that is
        not a non-empty list all yield ``None``. Navigation and the rewind only
        ever *read* through here, so a damaged segment can never crash the CLI.
        """
        index = _safe_int(history_index, -1)
        if index < 0 or not self.session_dir:
            return None
        path = os.path.join(self.session_dir, f"history_{index}.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                segment = json.load(f)
        except Exception:
            return None
        if not isinstance(segment, list) or not segment:
            return None
        return [m for m in segment if isinstance(m, dict)]

    def _segment_for(self, history_index):
        """Return the messages of a segment, preferring the live transcript.

        ``_persist()`` only runs on quit (and at a compaction rollover), so the
        ``history_{n}.json`` file on disk can lag arbitrarily far behind the
        running conversation. For the *current* segment the in-memory transcript
        is therefore the authoritative copy -- reading the file instead used to
        silently drop everything said since the last save (a ``/reset`` could
        truncate to a state older than the turn it was asked to keep). Older
        segments are immutable within their lifetime, so they are read from disk.
        """
        index = _safe_int(history_index, -1)
        if index < 0:
            return None
        if index == self.history_index:
            live = [m for m in self.messages if isinstance(m, dict)]
            if live:
                return live
        return self._load_segment(index)

    def _segment_upto(self, record):
        """Load a recorded turn's segment and truncate it at its index.

        Returns the messages reproducing the conversation state at the end of
        that turn, or None if the segment could not be loaded (never raises: a
        missing or moved segment must not crash navigation). Both recorded
        numbers are coerced and the index is clamped into the segment, so a
        stale or hand-edited recorder entry cannot slice outside it.
        """
        segment = self._segment_for(record.get("history_file"))
        if not segment:
            self.console.note("Could not load the history segment for that turn.", "error")
            return None
        index = max(0, min(_safe_int(record.get("index"), 0), len(segment) - 1))
        return segment[:index + 1]

    def _reset_history(self, keep_count, record, force=True):
        """Rewind the conversation to the end of a recorded turn.

        ``keep_count`` is how many recorder entries to keep (the resolved
        position + 1 -- *not* ``record["turn"]``, which is display data and used
        to be trusted for slicing). The work is ordered so a failure cannot leave
        the live session remembering a state the disk did not accept:

          1. load the target segment and compute the truncated transcript;
          2. refuse (with a warning) when ``force`` is off and messages after the
             recorded turn exist -- an unrecorded tail must not be silently
             destroyed;
          3. persist the truncated ``history_{n}.json``, ``summary_history.json``
             and ``total_usage.json`` *first*, rolling the segment/summary back
             if either write fails;
          4. delete the now-orphaned higher segments (best-effort: a failure is
             a warning, not a rollback -- the rewind is already on disk);
          5. only then mutate the live session.

        Afterwards the session is really on segment ``n``: ``token_stats`` is
        reloaded from ``usage_{n}.json`` (so the next ``_persist()`` cannot write
        the later segment's counters over it), the remembered prompt size is
        dropped (it describes a transcript that no longer exists) and
        ``total_usage`` is left alone -- a rewind does not un-spend tokens.
        """
        target_index = _safe_int(record.get("history_file"), -1)
        full_segment = self._segment_for(target_index)
        if full_segment is None:
            self.console.note(
                "Could not load the history segment for that turn; "
                "the session is unchanged.", "error")
            return False

        index = max(0, min(_safe_int(record.get("index"), 0), len(full_segment) - 1))
        messages = full_segment[:index + 1]
        trailing = max(len(full_segment) - len(messages), 0)
        if not force and trailing:
            self.console.note(
                f"{trailing} message(s) after turn {keep_count} were never recorded; "
                f"refusing to discard them. Use /reset {keep_count} to rewind anyway.",
                "warn")
            return False

        new_summary = [r for r in self.summary[:keep_count] if isinstance(r, dict)]
        try:
            save_history(messages, self.cache_dir, self.unique_id, target_index)
            save_summary(new_summary, self.cache_dir, self.unique_id)
            save_total_usage(self.total_usage, self.cache_dir, self.unique_id)
        except Exception as e:
            # Put the untouched segment and recorder back, so the on-disk state
            # still matches the (unchanged) in-memory session.
            try:
                save_history(full_segment, self.cache_dir, self.unique_id, target_index)
                save_summary(self.summary, self.cache_dir, self.unique_id)
            except Exception:
                pass
            self.console.note(
                f"Could not persist the rewind ({e}); the session is unchanged.", "error")
            return False

        archived = {}
        trimmed_tail_sha = None
        if self.event_log is not None and self._event_log_ready:
            try:
                if trailing:
                    trimmed = full_segment[index + 1:]
                    trimmed_tail_sha = self.event_log.put_blob(trimmed)
                for seg_index in history_segment_indices(self.session_dir):
                    if seg_index > target_index:
                        segment_messages = self._load_segment(seg_index)
                        if segment_messages is not None:
                            archived[str(seg_index)] = \
                                self.event_log.put_blob(segment_messages)
            except Exception:
                archived = {}

        removed = delete_segments_above(self.session_dir, target_index,
                                        console=self.console)

        if self.event_log is not None and self._event_log_ready:
            try:
                self.event_log.emit(
                    "reset", target_turn=keep_count,
                    target_segment=target_index, target_index=index,
                    kept_message_count=len(messages),
                    removed_files=list(removed or []),
                    archived_segment_blobs=archived,
                    trimmed_tail_sha256=trimmed_tail_sha)
            except Exception:
                pass

        self.messages = messages
        self._prompt_cut_state = {}
        self._last_prompt_cut = None
        # Keep the append-only log intact (it is the full journal), but do not
        # re-append restored messages that are already logged.
        self._memory_cursor = len(self.messages)
        self.history_index = target_index
        self.summary = new_summary
        self.token_stats = load_usage_segment(self.session_dir, target_index)
        self.last_prompt_tokens = 0
        self.last_prompt_message_count = 0

        self.console.note(
            f"Reset to turn {keep_count}: kept {len(self.messages)} messages "
            f"(history_{target_index}.json up to index {index}).", "ok")
        if removed:
            # Reported at "ok" level, not "info": info notes are hidden in the
            # default (non-verbose) view, which is exactly where the user needs to
            # know that files were deleted.
            self.console.note(
                f"Removed {len(removed)} later history/usage segment file(s).", "ok")
        self.console.note("Continuing: new turns will append to this state.", "info")
        return True

    def _warn_sudo(self):
        """Print a prominent red warning about --sudo mode.

        --sudo means the agent will never stop to ask before acting, so the user
        is effectively handing over unattended control of their machine (within
        the DENY-tier limits). We render it as a red box so it stands out on any
        real terminal (it degrades to a plain ASCII box when colour is off).
        """
        lines = [
            "SUDO MODE: the agent will NEVER ask for permission.",
            "All tool calls and shell commands run automatically and unattended.",
            "Only clearly-destructive (DENY-tier) commands are still refused.",
            "You are responsible for everything it does on this machine.",
        ]
        if self.tui_active:
            for line in lines:
                self.console.note(line, "error")
        else:
            self.console.print_box(lines, title="DANGER", fg="red")

    def _tui_info_line(self):
        """A one-line session summary for the fixed dashboard."""
        usage = getattr(self, "total_usage", {}) or {}
        tasks = (self.background_tasks.list()
                 if hasattr(self, "background_tasks") else [])

        running = sum(1 for task in tasks
                      if task.get("status") in ("running", "cancelling"))
        if tasks:
            background = (f"{running} of "
                          f"{plural(len(tasks), 'background task')} running")
        else:
            background = "no background tasks"
        return (f"{plural(usage_int(usage, 'tool_calls'), 'tool call')} · "
                f"{plural(usage_int(usage, 'llm_calls'), 'LLM call')} · "
                f"{background}")

    def _tui_header_lines(self):
        """The fixed dashboard content for --tui."""
        from . import __version__ as version
        if getattr(self.args, "sudo", False):
            permission = "sudo"
        elif getattr(self.args, "ask_permission", False):
            permission = "ask"
        else:
            permission = "auto"
        shell = "on" if shell_execution_enabled(self.args) else "off"
        planning = self.plan_strategy if self.plan_mode else "off"
        sep = f" {self.console.glyph('v')} "
        session_line = sep.join((
            f"version: {version}",
            f"session: {self.unique_id}",
        ))
        if self.restored_session:
            session_line += f"{sep}[restored]"
        access = (f"{sep}full access: on"
                  if getattr(self, "full_file_access", False) else "")
        lines = [
            session_line,
            f"model: {oneline(self.model or '(auto)', 56)}",
            f"server: {oneline(self.server_url, 56)}",
            f"dir: {oneline(self.allowed_dir, 56)}",
            sep.join((f"permissions: {permission}", f"shell: {shell}")) + access,
            sep.join((f"compaction: {self.compaction_strategy}",
                      f"planning: {planning}")),
        ]
        badge = self._context_badge()
        if badge:
            lines.append(f"context: {badge}")
        return lines

    def _tui_history_turns(self):
        """User/assistant turns to prime the TUI core view after a restore."""
        persistent = {id(message) for message in self._persistent_messages}
        turns = []
        for message in self.messages:
            role = message.get("role")
            content = media.content_text(message.get("content"))
            if role not in ("user", "assistant") or not content:
                continue
            if id(message) in persistent:
                continue
            if role == "user" and _is_loop_injected(message):
                continue
            turns.append((role, content))
        return turns[-40:]

    def print_welcome(self):
        """Render the startup banner for this session."""
        print_welcome(self.allowed_dir, self.server_url, self.args,
                      self.unique_id, self.cache_dir, self.model,
                      console=self.console)

    def print_announcements(self):
        """Print the info / warning banners that depend on the CLI flags.

        All of these use the ``ok`` / ``warn`` levels (never ``info``) so they
        still reach the user in the quiet, default (non-verbose) view: a missing
        API key, unrestricted shell execution and --sudo are exactly the things
        that must not be hidden behind --verbose.
        """
        self.console.announce_api_key(
            present=bool(self.api_key),
            source=self.settings.api_key_env,
            model=self.model or "")

        if shell_execution_enabled(self.args):
            self.console.announce_shell(
                prompts_disabled=sudo_disables_prompts(self.args))

        if getattr(self, "full_file_access", False):
            self.console.note(
                "Full File Access Mode enabled: file tools and shell working "
                "directories may access paths outside --allowed-dir.",
                "warn")

        # --sudo hands the agent unattended control, so make that impossible to miss.
        if sudo_disables_prompts(self.args):
            self._warn_sudo()

        if self.enable_subagents:
            self.console.note(
                f"Sub-agents enabled ({len(self.subagents_registry)} available: "
                f"{', '.join(self.subagents_registry)}).", "ok")

        if self.enable_skills:
            self.console.note(
                "Skills enabled: run_skill executes the Python scripts stored in "
                "the .mini directory (arbitrary code execution, even without "
                "--enable-shell). Only enable this for a directory you trust.",
                "warn")

    def _print_session_id(self):
        """Print the session's unique id as a minimal "Assistant" turn.

        The id is rendered as an assistant-styled (green) turn carrying *only*
        the id in brackets, so the user can see / copy the id this conversation
        is being saved under without adding another line to the banner.

        A divider line precedes it -- it is the first assistant-style line the
        user sees. The context bar rides on this header too: a new session
        starts at (roughly) the system-prompt size, and a restored session
        shows the history already loaded, so both are visible before the first
        reply.
        """
        self.console.divider()
        self.console.turn("Assistant", f"[{self.unique_id}]", accent="green",
                          badge=self._context_badge())

    def show_resume_choice(self):
        """Prompt for the resume choice and return its label.

        Returns one of ``"resume"``, ``"new"`` or ``"exit"``. The prompt
        degrades cleanly on a non-TTY / piped console: an EOF / Ctrl-C (``read_line``
        returns None) is treated as ``"exit"`` so the loop never spins on unread input.
        """
        while True:
            self.console.question_box("Question to User", [
                "Resume previous session? A previous session was found.",
                "",
                "1) Resume the previous session (continue where you left off)",
                "2) Start a new session (empty history)",
                "3) Exit (start nothing)",
            ])
            prompt = (""
                      if self.tui_active else
                      self.console.style("Type 1, 2, or 3: ", fg="yellow"))
            answer = self.console.read_line(prompt)
            if answer is None:
                # EOF / Ctrl-C at the offer -> graceful exit, no session written.
                return "exit"
            choice = answer.strip().lower()
            if choice in ("1", "resume"):
                return "resume"
            if choice in ("2", "new"):
                return "new"
            if choice in ("3", "exit"):
                return "exit"
            self.console.note("Please choose 1, 2, or 3.", "warn")

    def run(self, initial_prompt=None):
        """Drive the agent loop until the user quits."""
        if isinstance(self.console, tui_mod.TuiConsole):
            # Before a session exists we are still answering resume/settings
            # questions; "No conversation yet" would be misleading.
            self.console.set_empty_hint(False)
        if self.tui and isinstance(self.console, tui_mod.TuiConsole):
            if not self.console.active and not self.console.start_tui():
                # --tui on requested the fixed view, but this terminal cannot
                # host it (piped output, an unsupported TERM, ...). Fall back
                # to the scrolling console instead of leaving self.tui true
                # with no frame on screen.
                self.tui = False
                self.console.note(
                    "TUI is not available on this terminal; using the "
                    "scrolling console.", "warn")

        # The plain console shows the mark immediately, even before the resume
        # offer; print_welcome() shows it again with the session info once a
        # session has actually started. The TUI has the persistent banner.
        if not self.tui_active:
            self.console.print_mark()

        # The resume offer comes first. Settings are loaded only after the
        # user chooses to resume or start a session, so the banner and the
        # announcements describe the session that was actually chosen.
        try:
            self.start_session()
            if isinstance(self.console, tui_mod.TuiConsole):
                self.console.set_empty_hint(True)
            if not self.tui_active:
                self.print_welcome()
            self.print_announcements()
            self._warn_compaction_budget()
            if self.tui_active:
                self.console.set_summary(self._tui_header_lines())
                self.console.set_info_provider(self._tui_info_line)
                if self.restored_session:
                    self.console.load_history(self._tui_history_turns())
            else:
                self._print_session_id()
                self._emit_tip()

            # The --prompt value is a one-shot initial turn: it is sent verbatim
            # and then cleared, so later turns come from the user (manual mode) or
            # are produced automatically by the loop (auto mode).
            pending = initial_prompt
            while True:
                user_input = pending if pending is not None else self._read_user_line()
                if user_input is None or user_input.lower() in self.EXIT_COMMANDS:
                    self.console.note("Thank you. Goodbye! Saving history...", "info")
                    break
                was_preset = pending is not None
                if was_preset:
                    self.console.rule(title="Preset prompt", char="=", fg="cyan")
                    self.console.short_divider()
                    self.console.turn("You", user_input, accent="cyan")
                    pending = None
                # Interactive slash commands are handled in place and never
                # reach the LLM (and do not appear as a "You" turn in the TUI).
                if user_input.startswith("/") and self._handle_command(user_input):
                    continue
                if self.tui_active and not was_preset:
                    self.console.turn("You", user_input, accent="cyan")
                self._run_turn(user_input)
        except _Abort:
            # Ctrl-C during a permission prompt already saved the session.
            return
        except KeyboardInterrupt:
            # Stop the fixed view first so the reason, the save note and the
            # good-bye box all land on the normal screen. A cancellation is a
            # normal end to the session: keep the farewell summary (including
            # any background tasks this interrupt cancelled).
            if self.tui_active:
                self.console.stop_tui()
            self.console.note(
                "Interrupting: Mini Code Exiting... Background tasks "
                "cancelled; session saved.", "error")
            self.shutdown()
            return
        except Exception as e:
            self.shutdown(farewell=False)
            self.console.note(f"Exception {e}. Exiting...", "error")
            return
        finally:
            # A SystemExit/fatal path can bypass shutdown(); make sure
            # background work never outlives the session.
            background_cancelled = len(self.background_tasks.running())
            self.background_tasks.shutdown()
            if background_cancelled:
                self._exit_background = max(
                    getattr(self, "_exit_background", 0), background_cancelled)
            if self.tui_active:
                self.console.stop_tui()
        self.shutdown()

    @property
    def tui_active(self):
        """Whether the fixed TUI frame is currently on screen."""
        return (self.tui and isinstance(self.console, tui_mod.TuiConsole)
                and self.console.active)

    def _emit_tip(self):
        """Point at the history/navigation commands once, at startup."""
        tip = ("Tip: Shift+Enter (or Ctrl-J) for a new line, Enter to send. "
               "/history to browse the conversation, /history <n> to inspect a "
               "turn, /reset <n> to rewind. Type /help for all commands.")
        if self.plan_mode:
            tip = ("Tip: Shift+Enter (or Ctrl-J) for a new line, Enter to send. "
                   "/plan to show the current goal + plan, /skip-plan <prompt> to "
                   "send one prompt without planning, /history to browse the "
                   "conversation, /history <n> to inspect a turn, /reset <n> to "
                   "rewind. Type /help for all commands.")
        if self.tui:
            tip = (tip + " TUI: ↑/↓ history, ←/→ edit, Home/End, "
                   "Ctrl-A/E/K/U/L.")
        self.console.emit(self.console.style(tip, dim=True, fg="cyan"))

    def _warn_compaction_budget(self):
        """Warn when the compaction budget came from the unknown-model fallback.

        An unknown model gets a deliberately conservative window, so the user
        should know the limit is a guess they can override rather than a
        measured value. This is a startup warning (it describes the run's
        configuration, not a turn), so it is printed with the other
        announcements rather than after the session has been settled.
        """
        if self.compaction_budget.source == "default":
            self.console.note(
                f"Unknown model {self.model!r}: assuming a "
                f"{self.compaction_budget.context_window:,}-token context window, so "
                f"history compacts at {self.compaction_budget.token_limit:,} input "
                f"tokens (+{self.compaction_budget.reserved_output_tokens:,} reserved "
                f"for the reply). Override with --max-context-tokens.", "warn")

    def _run_turn(self, user_input, skip_plan=False):
        """Run one user turn: record it, step until the model stops, then review.

        A step that makes no tool calls ends the turn. In plan mode the loop then
        asks the model to review the plan and takes one more step, so the review
        can drive further work. The extra step happens *outside* the plan-mode
        branch's result: a reply with no tool calls must always end the turn,
        otherwise non-plan sessions re-call the model forever.

        ``skip_plan`` is set by ``/skip-plan PROMPT``: the turn is sent normally,
        but no plan is authored or reviewed for it (plan mode itself stays on for
        later turns).

        The planning *strategy* changes the plan/review wiring only:

          * ``plan-verify2`` (default) -- author a plan, then verify completion with one
            machine-readable verdict (``STATUS: DONE`` / ``INCOMPLETE``). DONE
            ends the turn immediately, with no post-review step. An unfinished
            verdict re-queues the outstanding work and lets the agent act; a
            second verify follows when the work settles again. If the agent
            makes no tool call after an unfinished verdict, the turn ends
            instead of verifying forever.
          * ``plan-verify`` -- author a plan, review it when the work settles,
            then keep the post-review step only when it calls a tool. A no-tool
            answer is shown to the user and ends the turn without being stored.
          * ``plan-verify-step`` -- same plan and review, but always run one
            extra step and keep whatever that step says.
          * ``open-plan`` -- the agent owns a plan document and maintains it
            itself; the loop neither authors nor reviews a plan.

        ``--allow-nudge`` applies to every strategy when plan mode is active:
        a text-only reply without an explicit completion marker gets up to
        ``--nudge-limit`` continuation messages before the strategy's normal
        review/end path runs.

        ``--strict-verify`` swaps in evidence-based review/verify prompts and,
        with ``open-plan``, adds a verification pass after the work settles.
        ``--runtime-strategy`` may inject a recovery prompt after repeated tool
        failures, and ``prompt-change-plan`` then starts a fresh plan.
        """
        if self._repair_dangling_tool_calls():
            self.console.note(
                "Repaired an interrupted tool call in history.", "warn")
        user_message = {"role": "user", "content": user_input}
        if self._pending_images:
            user_message["content"] = media.user_content(
                user_input, self._pending_images)
            self._pending_images = []
        self._append_message(user_message, "user")
        self.console.pause_point()
        self._text_only_nudges = 0
        verify_pending_action = False
        self._runtime_prompts_this_turn = 0
        self._turn_goal = user_input
        self._reset_runtime_recovery()
        self._runtime_pending_prompt = None
        self._runtime_pending_replan = False

        if self.plan_mode and not skip_plan:
            self._record_goal_request(user_input)
            if self.plan_strategy == planning.OPEN_PLAN:
                self.console.note(
                    "Open-plan mode: the agent maintains its own plan document.",
                    "info")
            else:
                self.console.note("Generating plan for agent.", "info")
                self._generate_plan_and_inject(user_input)
                self.console.note("Plan generated.", "info")
        elif self.plan_mode and skip_plan:
            self.console.note(
                "Skipping plan generation and review for this prompt.", "warn")

        while True:
            should_continue = self._step()
            self._persist()
            if should_continue:
                # A tool call or a recovered reply means the text-only nudge
                # budget starts fresh at the next settle.
                self._text_only_nudges = 0
                verify_pending_action = False
                self.console.note(
                    "Continuing with LLM calls until no more tool calls.", "info")
                continue
            self.console.note("LLM seems to have to an end of the task.", "info")
            # A text-only reply is a checkpoint, not necessarily completion.
            # With --allow-nudge, ask the model to continue (bounded) before
            # paying for a full plan review. An explicit DONE/complete marker
            # skips the nudge and goes straight to the review.
            if (self.plan_mode and not skip_plan and self.allow_nudge
                    and self._text_only_nudges < self.nudge_limit
                    and not _looks_complete(self._last_assistant_text())):
                self._text_only_nudges += 1
                self.console.note(
                    "The model stopped without a tool call; asking it to "
                    "continue before reviewing the plan.", "info")
                self._append_message({"role": "user",
                                      "content": TEXT_ONLY_NUDGE}, "nudge")
                self._persist()
                continue
            if (not self.plan_mode or skip_plan):
                return
            if (self.plan_strategy == planning.OPEN_PLAN
                    and not self.strict_verify):
                return
            if (self.plan_strategy == planning.PLAN_VERIFY2
                    or (self.plan_strategy == planning.OPEN_PLAN
                        and self.strict_verify)):
                if verify_pending_action:
                    # The previous verdict said the plan was unfinished, but the
                    # agent then stopped without a tool call. Verifying the same
                    # transcript again would loop forever, so end the turn.
                    self.console.note(
                        "Plan verification reports unfinished work, but the "
                        "model made no tool call; ending the turn.", "warn")
                    return
                self.console.note("Verifying the plan status.", "info")
                status, summary = self._verify_plan_completion()
                self._persist()
                if status == planning.VERIFY_DONE:
                    self.console.note("Plan verification: DONE.", "ok")
                    return
                label = ("INCOMPLETE" if status == planning.VERIFY_INCOMPLETE
                         else "UNKNOWN")
                self.console.note(
                    f"Plan verification: {label}; letting the agent continue.",
                    "info")
                if summary and summary.strip():
                    # Loop bookkeeping, not user-authored (see
                    # _LOOP_INJECTED_USER_PREFIXES). The next _step sees the
                    # outstanding tasks and can act on them.
                    label = ("Plan verification (open-plan):"
                             if self.plan_strategy == planning.OPEN_PLAN
                             else "Plan verification (from CURRENT_PLAN.md):")
                    self._append_message({
                        "role": "user",
                        "content": label + "\n%s" % summary.strip(),
                    }, "plan_verify")
                    self._persist()
                verify_pending_action = True
                continue
            self.console.note("Reviewing the plan, if everything is done.", "info")
            self._review_plan_completion()
            self._persist()
            # One more step so the review can drive further work. plan-verify
            # deliberately does not append a no-tool final step: it is shown to
            # the user and ends the turn, while a tool-calling step is kept and
            # the loop continues normally. Persist before deciding so the
            # review step's messages are recorded even when it ends the turn.
            keep_final = self.plan_strategy != planning.PLAN_VERIFY
            should_continue = self._step(keep_final_response=keep_final)
            self._persist()
            if not should_continue:
                return

    # -- event log (sidecar for audit / training-data export) --------------

    def _event_settings_snapshot(self):
        values = {}
        for spec in settings_mod.SPECS:
            if spec.attr == "api_key":
                continue
            values[spec.name] = self.settings.values.get(spec.attr,
                                                          spec.default)
        values["api_key_present"] = bool(self.api_key)
        return values

    def _event_features(self):
        return {
            "model": self.model,
            "server_url": self.server_url,
            "allowed_dir": self.allowed_dir,
            "full_file_access": bool(getattr(self, "full_file_access", False)),
            "plan_mode": bool(getattr(self, "plan_mode", False)),
            "plan_strategy": getattr(self, "plan_strategy", None),
            "compaction_strategy": getattr(self, "compaction_strategy", None),
            "strict_verify": bool(getattr(self, "strict_verify", False)),
            "allow_nudge": bool(getattr(self, "allow_nudge", False)),
            "nudge_limit": getattr(self, "nudge_limit", None),
            "runtime_strategy": getattr(self, "runtime_strategy", None),
            "enable_shell": shell_execution_enabled(self.args),
            "enable_subagents": bool(getattr(self, "enable_subagents", False)),
            "enable_skills": bool(getattr(self, "enable_skills", False)),
            "enable_background": bool(getattr(self, "enable_background", False)),
            "dynamic_todo_tracking": bool(
                getattr(self, "dynamic_todo_tracking", False)),
            "scratchpad": bool(getattr(self, "scratchpad", False)),
            "auto_mode": bool(getattr(self.args, "auto_mode", False)),
            "sudo": sudo_disables_prompts(self.args),
            "ask_permission": bool(getattr(self.args, "ask_permission", False)),
            "verbose": bool(getattr(self.args, "verbose", False)),
            "display_mode": getattr(self, "display_mode",
                                    getattr(self.args, "display_mode", "normal")),
            "temperature": getattr(self.args, "temperature", None),
            "max_tokens": getattr(self.args, "max_tokens", None),
            "max_context_tokens": getattr(self.args, "max_context_tokens", None),
            "allowed_tools": getattr(self.args, "allowed_tools", None),
        }

    def _event_config_fields(self):
        if self.event_log is None:
            return {}
        tools = getattr(self, "llm_tools", []) or []
        tools_sha = self.event_log.put_blob(tools)
        tool_names = [((tool.get("function") or {}).get("name"))
                      for tool in tools if isinstance(tool, dict)]
        system_prompt = ""
        messages = getattr(self, "messages", None) or []
        if messages and isinstance(messages[0], dict) \
                and messages[0].get("role") == "system":
            system_prompt = messages[0].get("content") or ""
        return {
            "settings": self._event_settings_snapshot(),
            "features": self._event_features(),
            "tools_sha256": tools_sha,
            "tool_names": [name for name in tool_names if name],
            "system_prompt_sha256": (
                self.event_log.put_blob(system_prompt)
                if system_prompt else None),
        }

    def _emit_session_start(self, restored=False):
        if self.event_log is None:
            return
        from . import __version__ as version
        fields = {
            "session_id": self.unique_id,
            "mini_code_version": version,
            "restored": bool(restored),
            "history_index": getattr(self, "history_index", 0),
        }
        try:
            prior_events = event_log_mod.load_events(self.session_dir)
            has_messages = any(
                event.get("type") == "message" for event in prior_events)
            fields.update(self._event_config_fields())
            self.event_log.emit("session_start", **fields)
            self._event_log_ready = True
            # Backfill message provenance for legacy/restored sessions only
            # when the log has no message events yet (avoid duplicates).
            if not restored or not has_messages:
                persistent = {id(m) for m in self._persistent_messages}
                for index, message in enumerate(self.messages):
                    if not isinstance(message, dict):
                        continue
                    if message.get("role") == "system":
                        source = "system"
                    elif id(message) in persistent:
                        source = "agent_md"
                    elif message.get("role") == "user":
                        text = media.content_text(
                            message.get("content") or "").lstrip()
                        if text.startswith(
                                "Here is a summary of our earlier conversation"):
                            source = "compaction_summary"
                        elif _is_loop_injected(message):
                            source = "loop_injected"
                        else:
                            source = "user"
                    else:
                        source = message.get("role", "unknown")
                    self._log_message_at(index, message, source)
        except Exception:
            pass

    def _log_message_at(self, index, message, source, **meta):
        if not (self.event_log is not None and self._event_log_ready):
            return
        if self._suppress_message_events:
            return
        try:
            sha = self.event_log.record_message(message)
            self.event_log.emit(
                "message", source=str(source), message_sha256=sha,
                segment=getattr(self, "history_index", 0),
                index=int(index), role=message.get("role"), **meta)
        except Exception:
            pass

    def _append_message(self, message, source="unknown", **meta):
        self.messages.append(_stamp_message(message))
        self._log_message_at(len(self.messages) - 1, message, source, **meta)
        return message

    def _log_tool_call(self, call_id, name, params):
        if not (self.event_log is not None and self._event_log_ready):
            return
        if self._suppress_message_events:
            return
        try:
            self.event_log.emit(
                "tool_call", call_id=call_id or "", name=name or "",
                params=params if isinstance(params, dict) else {})
        except Exception:
            pass

    def _log_tool_result(self, call_id, name, params, result, duration_ms):
        if not (self.event_log is not None and self._event_log_ready):
            return
        if self._suppress_message_events:
            return
        try:
            text = "" if result is None else str(result)
            ok = not text.startswith(("Error", "User denied",
                                      "Command refused", "Refused"))
            self.event_log.emit(
                "tool_result", call_id=call_id or "", name=name or "",
                params=params if isinstance(params, dict) else {},
                ok=ok, result_chars=len(text),
                result_sha256=__import__("hashlib").sha256(
                    text.encode("utf-8", "replace")).hexdigest(),
                duration_ms=round(float(duration_ms or 0.0), 1))
        except Exception:
            pass

    def _log_permission(self, name, params_str, shell_cmd, tier, reason,
                        granted):
        if not (self.event_log is not None and self._event_log_ready):
            return
        try:
            self.event_log.emit(
                "permission", name=name or "", params_text=params_str or "",
                shell_cmd=shell_cmd, tier=tier, reason=reason,
                granted=bool(granted))
        except Exception:
            pass

    def _log_settings_change(self, old_snapshot, old_model, old_server_url,
                             old_api_key_present):
        if not (self.event_log is not None and self._event_log_ready):
            return
        try:
            if self.api_key:
                self.event_log.add_secret(self.api_key)
            new_snapshot = self._event_settings_snapshot()
            changes = {}
            keys = set(old_snapshot or {}) | set(new_snapshot or {})
            for key in sorted(keys):
                if key == "api_key_present":
                    continue
                before = (old_snapshot or {}).get(key)
                after = new_snapshot.get(key)
                if before != after:
                    changes[key] = {"old": before, "new": after}
            fields = {
                "changes": changes,
                "api_key_changed": bool(old_api_key_present)
                != bool(self.api_key),
                "model_before": old_model,
                "model_after": self.model,
                "server_url_before": old_server_url,
                "server_url_after": self.server_url,
            }
            fields.update(self._event_config_fields())
            self.event_log.emit("settings_change", **fields)
        except Exception:
            pass

    def _call_llm(self, purpose, messages, **kwargs):
        """Call the model server and log the exact request/response."""
        # ``event_extra`` describes the request to the event log only; it is
        # not an argument of the underlying OpenAI-compatible call.
        event_extra = kwargs.pop("event_extra", None)
        request_id = None
        started = time.monotonic()
        if self.event_log is not None and self._event_log_ready:
            try:
                request_id = self.event_log.log_llm_request(
                    purpose, messages,
                    model=kwargs.get("model"),
                    server_url=kwargs.get("server_url"),
                    temperature=kwargs.get("temperature"),
                    max_tokens=kwargs.get("max_tokens"),
                    timeout=kwargs.get("timeout"),
                    tools=kwargs.get("tools"),
                    segment=getattr(self, "history_index", None),
                    extra=event_extra)
            except Exception:
                request_id = None
        self._last_llm_request_id = request_id
        try:
            result = utils.call_openai_server(messages, **kwargs)
        except BaseException as exc:
            if request_id is not None:
                try:
                    self.event_log.log_llm_response(
                        request_id, purpose, ok=False,
                        error=f"{type(exc).__name__}: {exc}",
                        duration_ms=(time.monotonic() - started) * 1000.0)
                except Exception:
                    pass
            raise
        if request_id is not None:
            try:
                content, tool_calls, usage, reasoning = \
                    utils.unpack_llm_result(result)
                ok = (usage is not None or content is not None
                      or bool(tool_calls))
                self.event_log.log_llm_response(
                    request_id, purpose,
                    content=content, tool_calls=tool_calls, usage=usage,
                    reasoning_content=reasoning, ok=ok,
                    error=None if ok else "llm call failed",
                    duration_ms=(time.monotonic() - started) * 1000.0)
            except Exception:
                pass
        return result

    def _save_settings(self):
        """Persist the effective settings into this session's cache folder."""
        try:
            self.settings.save(self.session_dir)
        except OSError as e:
            self.console.note(f"Could not save session settings: {e}", "warn")

    def _save_last_session_pointer(self):
        """Record this session's directory in --allowed-dir/.mini.

        Writes the .mini pointer that a later --load-last-session (or the resume
        offer) reads via :func:`persistence.find_last_session_dir`. Best-effort:
        never raises, so a pointer hiccup can never break the session.

        Skipped for *background* sessions: a sub-agent's isolated child session
        must never become the user's "last session", or delegating once would
        silently redirect the user's next --load-last-session into a throwaway
        sub-agent folder.
        """
        if self.background_mode or not self.allowed_dir:
            return
        save_last_session_pointer(self.allowed_dir, self.session_dir,
                                  console=self.console)

    # -- autonomous drive (used by sub-agents) ------------------------------

    def _drive_auto(self, initial_task, max_steps=None, should_stop=None):
        """Run unattended to completion and return the final assistant answer.

        Appends ``initial_task`` as a user turn, then keeps stepping until the
        model makes no further tool calls (auto-mode). ``max_steps`` caps the
        number of model calls so a misbehaving sub-agent cannot loop forever.

        The sub-agent records its work in its own cache dir: every step persists
        history / recorder / usage into the child's own session folder, and it
        seeds CURRENT_GOAL.md / CURRENT_PLAN.md (in plan mode) so each sub-session
        is self-contained and easy to inspect or resume. A final record is left
        even on a mid-run failure (the seeded goal is marked finished).
        """
        self._append_message(
            {"role": "user", "content": initial_task}, "user")
        # Seed the goal up front so the child keeps a self-contained record in
        # its own cache dir (a sub-agent always records a goal, independent of
        # the parent's --plan flag). We use the child's own plan_manager here so
        # nothing is written to the parent's session folder.
        from .plan import PlanManager
        child_plan = PlanManager(os.path.join(self.cache_dir, self.unique_id), enabled=True)
        child_plan.write_goal(initial_task)
        steps = 0
        # How the run ended, so the caller can explain a truncated answer
        # instead of reporting "no output" (the common case when the cap is hit
        # mid-tool-call, where there is no final assistant text at all).
        self.stop_reason = "finished"
        self.steps_taken = 0
        try:
            while True:
                if should_stop is not None and should_stop():
                    self.console.note("Sub-agent task cancelled; stopping.", "warn")
                    self.stop_reason = "cancelled"
                    break
                should_continue = self._step()
                self._persist()
                steps += 1
                self.steps_taken = steps
                if max_steps and steps >= max_steps:
                    self.console.note(
                        f"Sub-agent reached max_steps ({max_steps}); stopping.", "warn")
                    self.stop_reason = "max_steps"
                    break
                if not should_continue:
                    break
            return self._last_assistant_text()
        finally:
            # Leave a clean, finished record in the child's cache dir even on an
            # error / early stop, so the sub-session is never left open.
            child_plan.mark_finished()
            self._persist()

    def _last_assistant_text(self):
        """Return the content of the most recent assistant (non tool-call) turn."""
        for m in reversed(self.messages):
            if m.get("role") == "assistant" and not m.get("tool_calls"):
                return media.content_text(m.get("content"))
        return ""

    # -- plan mode ---------------------------------------------------------

    def _record_goal_request(self, user_input):
        """Record the user's latest request in the plan-mode tracking files.
        """
        stripped = user_input.strip()
        if not stripped or stripped.startswith("/"):
            return
        self.plan_manager.write_goal(stripped)

    def _verify_context_tokens(self):
        """Token budget for transcripts embedded in plan/review/verify prompts."""
        raw = getattr(self.args, "verify_context_tokens", 0)
        try:
            raw = int(raw)
        except (TypeError, ValueError):
            raw = 0
        return raw if raw > 0 else None

    def _prompt_cut_budget(self):
        """Per-request prompt budget in estimated tokens (0 disables cutting)."""
        raw = getattr(self.args, "prompt_cut_tokens", 0) or 0
        try:
            raw = int(raw)
        except (TypeError, ValueError):
            return 0
        return max(0, raw)

    def _prompt_cut_stats(self, budget, mode, request_messages):
        """Describe how much the request copy shrank, for state/logging.

        ``request_messages`` is the cut copy that is about to be sent; the
        persisted ``self.messages`` is untouched, so comparing the two is what
        tells a protocol client (or the event log) how big the real request was
        as opposed to the full-transcript estimate.
        """
        stats = {"budget": int(budget), "mode": str(mode)}
        try:
            before = tokens_mod.estimate_messages_tokens(self.messages)
            after = tokens_mod.estimate_messages_tokens(request_messages)
        except Exception:
            return stats
        clipped = sum(
            1 for original, sent in zip(self.messages, request_messages)
            if original.get("content") != sent.get("content"))
        stats.update({
            "estimated_before": int(before),
            "estimated_after": int(after),
            "saved_tokens": max(0, int(before) - int(after)),
            "clipped_messages": clipped,
        })
        return stats

    def prompt_cut_snapshot(self):
        """Last request's prompt-cut stats, or ``None`` when cutting is off.

        Protocol clients use this so the context they report (and the bar the
        user sees) describes the request actually sent rather than the uncut
        transcript estimate.
        """
        stats = getattr(self, "_last_prompt_cut", None)
        return dict(stats) if stats else None

    def _run_evidence_command(self, command, cwd, timeout, shell=False):
        """Run one evidence command in its own process group, cancellably.

        ``--verify-command`` runs arbitrary user-supplied shell commands, so a
        timeout or protocol cancel must kill the whole shell pipeline rather
        than leaking children.  Polling ``console.is_cancelled`` also makes
        cancellation immediate instead of waiting for the protocol's SIGINT
        fallback.
        """
        process = subprocess.Popen(
            command, shell=shell, cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True)
        cancel_check = getattr(self.console, "is_cancelled", None)
        deadline = time.monotonic() + max(float(timeout), 0.1)
        try:
            while True:
                if callable(cancel_check) and cancel_check():
                    raise utils.LLMCancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    stdout, stderr = process.communicate(
                        timeout=min(0.1, remaining))
                    return process.returncode, stdout or "", stderr or ""
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            tools._terminate_process_tree(process)
            try:
                process.communicate(timeout=1)
            except Exception:
                pass
            raise

    def _verification_evidence(self):
        """Collect tool-grounded evidence for the completion verifier.

        The verifier used to see only the assistant's own narrative.  This
        adds the most recent tool outputs, a read-only git snapshot (when
        available) and the exit/output of any explicit --verify-command.
        Returns ``(evidence_text, failed_commands)``.

        Note: this evidence is included in verifier prompts, which are logged
        to the session event log like every other model request.  The event
        log applies best-effort redaction (active API key, secret-looking env
        values, bearer tokens, URL credentials) but arbitrary command output
        can still contain sensitive data; avoid printing secrets from
        ``--verify-command`` if session logs may be exported or shared.
        """
        commands = getattr(self.args, "verify_command", None) or []
        if isinstance(commands, str):
            commands = [commands] if commands.strip() else []
        grounded = bool(getattr(self.args, "grounded_verify", False)) or bool(commands)
        if not grounded:
            return "", []
        parts = []
        tool_messages = [
            message for message in self.messages
            if isinstance(message, dict) and message.get("role") == "tool"]
        for message in tool_messages[-6:]:
            content = media.content_text(message.get("content"))
            if content.strip():
                parts.append("recent tool output:\n"
                             + prompt_cut.clip_text(content, 1500))
        allowed = getattr(self, "allowed_dir", None)
        if allowed and os.path.isdir(allowed):
            for label, argv in (
                    ("git status --short", ["git", "status", "--short"]),
                    ("git diff --stat", ["git", "diff", "--stat"])):
                try:
                    returncode, stdout, _stderr = self._run_evidence_command(
                        argv, cwd=allowed, timeout=10)
                except Exception:
                    continue
                output = (stdout or "").strip()
                if returncode == 0 and output:
                    parts.append(label + ":\n"
                                 + prompt_cut.clip_text(output, 2000))
        failed = []
        for command in commands:
            timeout = min(int(getattr(self.args, "tool_timeout", 120) or 120),
                          300)
            try:
                returncode, stdout, stderr = self._run_evidence_command(
                    command, cwd=allowed or ".", timeout=timeout, shell=True)
                output = "\n".join(
                    piece for piece in (stdout or "", stderr or "")
                    if piece.strip()).strip()
                parts.append(
                    "verification command: %s\nexit code: %d\n%s"
                    % (command, returncode,
                       prompt_cut.clip_text(output, 4000)))
                if returncode != 0:
                    failed.append(command)
            except utils.LLMCancelled:
                raise
            except subprocess.TimeoutExpired:
                parts.append("verification command: %s\nTIMED OUT after %ss"
                             % (command, timeout))
                failed.append(command)
            except Exception as exc:  # noqa: BLE001 - evidence is best effort
                parts.append("verification command: %s\nfailed to run: %s"
                             % (command, exc))
                failed.append(command)
        return ("\n\n".join(parts) or "(no tool evidence collected)", failed)

    def _generate_plan_and_inject(self, current_instruction, recovery=False):
        """Ask the model to author a plan for the current instruction.

        ``recovery`` marks the plan as a post-failure re-plan: it gets its own
        label and, in ``open-plan`` mode, is not written into
        ``CURRENT_PLAN.md`` because that document belongs to the agent.
        """
        self.console.pause_point()
        plan_prompt_text = prompts.plan_prompt(
            self.messages, current_instruction,
            max_tokens=self._verify_context_tokens())
        plan_text = ""
        self._begin_activity("generating plan")
        try:
            self.console.note(
                ("Generating a recovery plan for the current goal..."
                 if recovery else "Generating a plan for the current goal..."),
                "info")
            self.console.start_thinking("planning")
            # The loop's own bookkeeping requests (plan authoring / review /
            # compaction) are single user turns with no ``tools``, so the
            # server's thinking-mode rule does not require any assistant
            # reasoning text here; the field is simply not forwarded.
            response, _, usage, _ = utils.unpack_llm_result(
                self._call_llm(
                    "recovery_plan" if recovery else "plan_author",
                    [{"role": "user", "content": plan_prompt_text}],
                    # The generated plan can be long: leave it unlimited (the
                    # server decides the cap) rather than capping the
                    # step-by-step authoring.
                    max_tokens=None,
                    temperature=0.0,
                    model=self.model,
                    server_url=self.server_url,
                    api_key=self.api_key,
                    timeout=self.args.llm_timeout,
                    console=self.console,
                ))

            self._record_usage(usage)
            # The plan prompt is one message holding a flattened copy of the whole
            # transcript, so its prompt_tokens is a safe (slightly high) upper
            # bound on the transcript's own size -- worth keeping, since it is a
            # real count from this model rather than a character estimate.
            self._note_prompt_size(usage, len(self.messages))
            plan_text = response or ""
        except Exception as exc:
            self.console.note(f"Could not generate a plan: {exc}", "warn")
        finally:
            self.console.stop_thinking()
            self._end_activity()

        if not (recovery and self.plan_mode
                and self.plan_strategy == planning.OPEN_PLAN):
            # open-plan owns its document; the loop must not overwrite it.
            self.plan_manager.write_plan(plan_text)
        if plan_text and plan_text.strip():
            # Show the plan immediately; otherwise the user only sees it via
            # /plan or the file on disk.
            self.console.plan_box(
                plan_text.strip().splitlines(),
                title=("Recovery plan for the current goal" if recovery
                       else "Plan for the current goal"))
        else:
            self.console.note("No plan text was generated.", "warn")
        if plan_text and plan_text.strip():
            # Loop bookkeeping, not a user instruction: the leading text is one
            # of _LOOP_INJECTED_USER_PREFIXES, so the compaction tail scan skips
            # it when looking for the turn being answered.
            label = ("Recovery plan for the goal:\n" if recovery
                     else "Current plan for the goal (from CURRENT_PLAN.md):\n")
            self._append_message({
                "role": "user",
                "content": label + plan_text.strip(),
            }, "plan", kind=("recovery" if recovery else "author"))

    def _open_plan_document(self):
        """The agent-authored plan document, for strict open-plan verification."""
        try:
            return agent_files.read_text(
                agent_files.open_plan_path(self.allowed_dir), limit=8000)
        except Exception:
            return ""

    def _review_plan_completion(self):
        """Once the work looks done, review the plan's completion.
        """
        self.console.pause_point()
        evidence, failed_commands = self._verification_evidence()
        if failed_commands:
            summary = ("Verification command failed: "
                       + ", ".join(failed_commands) + "\n\n" + evidence)
            self.plan_manager.write_plan_summary(summary)
            self.console.note(
                "Verification command failed; plan marked unfinished.", "warn")
            self._append_message({
                "role": "user",
                "content": "Plan completion summary (from CURRENT_PLAN.md):\n%s"
                % summary.strip(),
            }, "plan_review")
            return True
        plan_prompt_text = prompts.plan_review_prompt(
            self.messages, self.plan_manager.goal or "",
            strict=self.strict_verify, evidence=evidence,
            max_tokens=self._verify_context_tokens())
        summary = ""
        self._begin_activity("reviewing plan")
        try:
            self.console.note("Reviewing the current plan...", "info")
            self.console.start_thinking("reviewing plan")
            response, _, usage, _ = utils.unpack_llm_result(
                self._call_llm(
                    "plan_review",
                    [{"role": "user", "content": plan_prompt_text}],
                    max_tokens=1024,
                    temperature=0.0,
                    model=self.model,
                    server_url=self.server_url,
                    api_key=self.api_key,
                    timeout=self.args.llm_timeout,
                    console=self.console,
                ))
            self._record_usage(usage)
            self._note_prompt_size(usage, len(self.messages))
            summary = response or ""
        except Exception as exc:
            self.console.note(f"Could not review the plan: {exc}", "warn")
        finally:
            self.console.stop_thinking()
            self._end_activity()

        # Persist the review summary to the plan document and re-inject it so
        # the model works from the review result.
        self.plan_manager.write_plan_summary(summary)
        if summary and summary.strip():
            # Another loop-injected user turn (see _LOOP_INJECTED_USER_PREFIXES).
            self._append_message({
                "role": "user",
                "content": "Plan completion summary (from CURRENT_PLAN.md):\n%s"
                % summary.strip(),
            }, "plan_review")

        return True


    def _verify_plan_completion(self):
        """Run the ``plan-verify2`` check and return ``(status, summary)``.

        The verdict is parsed from the reply by
        :func:`mini_code_cli.planning.parse_verify_status`; a missing or
        unreadable verdict returns ``None`` as the status. The reply is always
        written to ``CURRENT_PLAN.md`` for inspection. Unlike the review path,
        this method does not inject anything into the transcript: the caller
        only re-queues the outstanding work when the verdict says it is not
        done, so a DONE turn ends without leaving an orphan user message.
        """
        self.console.pause_point()
        evidence, failed_commands = self._verification_evidence()
        if failed_commands:
            summary = ("Verification command failed: "
                       + ", ".join(failed_commands) + "\n\n" + evidence)
            self.plan_manager.write_plan_summary(summary)
            self.console.note(
                "Verification command failed; marking unfinished.", "warn")
            return planning.VERIFY_INCOMPLETE, summary
        prompt_text = prompts.plan_verify_prompt(
            self.messages, self.plan_manager.goal or "",
            strict=self.strict_verify,
            plan_document=self._open_plan_document()
            if self.plan_strategy == planning.OPEN_PLAN else "",
            evidence=evidence,
            max_tokens=self._verify_context_tokens())
        summary = ""
        self._begin_activity("verifying plan")
        try:
            self.console.start_thinking("verifying plan")
            response, _, usage, _ = utils.unpack_llm_result(
                self._call_llm(
                    "plan_verify",
                    [{"role": "user", "content": prompt_text}],
                    max_tokens=2048 if self.strict_verify else 1024,
                    temperature=0.0,
                    model=self.model,
                    server_url=self.server_url,
                    api_key=self.api_key,
                    timeout=self.args.llm_timeout,
                    console=self.console,
                ))
            self._record_usage(usage)
            self._note_prompt_size(usage, len(self.messages))
            summary = response or ""
        except Exception as exc:
            self.console.note(f"Could not verify the plan: {exc}", "warn")
        finally:
            self.console.stop_thinking()
            self._end_activity()

        status = planning.parse_verify_status(summary)
        if not (self.plan_mode and self.plan_strategy == planning.OPEN_PLAN):
            # open-plan owns its document; do not add loop-authored sections.
            self.plan_manager.write_plan_summary(summary)
        return status, summary


    def _handle_compaction(self, compacted, tail=()):
        """Re-inject goal + plan into the compacted messages (plan mode).

        Plan-mode counterpart to the plan handling inside :meth:`maybe_compact`,
        which takes a ``plan_hook`` rather than the owning session so it can stay
        a network-free module-level helper. The loop wires in this method only
        when plan mode is on; it re-injects the goal + plan via
        :meth:`_apply_plan_to_compacted`, which also rewrites the tracking files
        to match. ``tail`` is the turn that is still in flight, which
        ``maybe_compact`` appends after the hook's messages.

        The hook must update ``compacted`` **in place**: ``maybe_compact``
        returns *that* list to the caller, which then assigns it to
        ``self.messages``. Rebinding (``self.messages = ...``) instead would be
        discarded a moment later, silently dropping the goal and plan -- which is
        exactly what happened before this was a slice assignment.
        """
        compacted[:] = self._apply_plan_to_compacted(compacted, tail)

    def _apply_plan_to_compacted(self, messages, tail=()):
        """Re-inject the current goal + plan after a history compaction.

        Compaction replaces the transcript with a summary, which would otherwise
        drop the goal the loop recorded and the plan it maintains. We read them
        back off disk and append them as fresh user turns so the model keeps
        working against the goal it is still trying to finish. The goal is
        appended last so it reads as the most recent instruction the model
        should act on -- ``maybe_compact`` then appends the in-flight turn, which
        is the same instruction verbatim.
        """
        if self.plan_mode and self.plan_strategy == planning.OPEN_PLAN:
            plan_text = agent_files.read_text(
                agent_files.open_plan_path(self.allowed_dir), limit=8000)
            plan_label = ("Your open-plan document (from .mini/PLAN.md):\n")
        else:
            plan_text = self.plan_manager.read_plan()
            plan_label = ("Here is the current plan for the active goal "
                          "(from CURRENT_PLAN.md):\n")
        goal_text = self.plan_manager.read_goal()

        # Recover the user's latest instruction from the *in-flight turn* -- not
        # from ``messages``, which by now holds the summary -- so a session that
        # compacts before its goal was recorded still restates the real
        # instruction instead of the summary text.
        current_input = self._tail_instruction(tail)
        if current_input and not goal_text:
            self.plan_manager.write_goal(current_input)
            goal_text = self.plan_manager.read_goal()

        rebuilt = list(messages)
        if plan_text and plan_text.strip():
            rebuilt.append({"role": "user",
                            "content": plan_label + plan_text})
        if goal_text and goal_text.strip():
            rebuilt.append({"role": "user",
                            "content": f"The current goal / latest user instruction (from CURRENT_GOAL.md):\n{goal_text}"})
        elif current_input:
            rebuilt.append({"role": "user", "content": current_input})
        return rebuilt

    @staticmethod
    def _tail_instruction(tail):
        """The real user instruction in the in-flight tail (not loop text)."""
        for message in reversed(list(tail or ())):
            if (isinstance(message, dict) and message.get("role") == "user"
                    and not _is_loop_injected(message)):
                return media.content_text(message.get("content"))
        return ""

    # -- compaction strategies --------------------------------------------

    def _compaction_prediction_hook(self, strategy, context):
        """Session callback used by ``maybe_compact`` for a strategy's extras."""
        if strategy == compaction_mod.CONTINUOUS_MEMORY:
            return self._memory_rollover(context)
        if strategy == compaction_mod.PREDICT_FILES:
            return self._predict_compaction_files(context)
        if strategy == compaction_mod.PREDICT_MESSAGES:
            return self._predict_compaction_messages(context)
        return []

    # -- continuous memory ------------------------------------------------

    def _memory_active(self):
        return (getattr(self, "compaction_strategy",
                        compaction_mod.DEFAULT_COMPACTION_STRATEGY)
                == compaction_mod.CONTINUOUS_MEMORY)

    def _memory_ensure(self):
        """Return the session's append-only MemoryLog (creating it lazily)."""
        if not self._memory_active():
            return None
        session_dir = getattr(self, "session_dir", None)
        if not session_dir:
            return None
        path = os.path.join(session_dir, continuous_memory_mod.LOG_FILENAME)
        if self._memory_log is None or self._memory_log.path != path:
            log = continuous_memory_mod.MemoryLog(path)
            self._memory_log = log
            if log.count():
                # A loaded log already contains the restored active segment;
                # baseline the cursor so old messages are not logged twice.
                self._memory_cursor = len(getattr(self, "messages", []) or [])
            else:
                self._memory_cursor = 0
        return self._memory_log

    def _memory_tool_store(self):
        """Resolver passed to the memory tools (always targets this session)."""
        if not self._memory_active():
            return None
        return self._memory_ensure()

    def _memory_sync(self, messages=None):
        """Append not-yet-logged messages from the active transcript."""
        if not self._memory_active():
            return
        log = self._memory_ensure()
        if log is None:
            return
        source = self.messages if messages is None else messages
        if not isinstance(source, list):
            return
        if self._memory_cursor > len(source):
            self._memory_cursor = len(source)
        index = self._memory_cursor
        while index < len(source):
            message = source[index]
            if isinstance(message, dict):
                try:
                    log.append(message, segment=self.history_index,
                               message_index=index)
                except Exception as exc:  # noqa: BLE001 - never break the loop
                    self.console.note(
                        f"Could not append to continuous memory: {exc}", "warn")
                    self._memory_cursor = index
                    return
            index += 1
            self._memory_cursor = index

    def _memory_rollover(self, context):
        """Flush the old transcript and return the checkpoint message."""
        log = self._memory_ensure()
        self._memory_sync(context.messages)
        count = log.count() if log is not None else 0
        last_id = log.last_id() if log is not None else 0
        return [continuous_memory_mod.checkpoint_message(count, last_id)]

    def _predict_compaction_files(self, context):
        """Run the ``predict-files`` strategy: summary + predicted reads.

        The prediction is a tool-enabled LLM call, but only read-only tools are
        advertised (and filtered) so a compaction can never modify the
        workspace. The predicted calls are executed against a local message
        list, giving a valid ``assistant(tool_calls)`` + ``tool`` exchange that
        is inserted after the summary.
        """
        read_only = set(compaction_mod.READ_ONLY_TOOLS)
        read_tools = [tool for tool in self.llm_tools
                      if (tool.get("function") or {}).get("name") in read_only]
        if not read_tools:
            self.console.note(
                "Compaction: no read-only tools available for predict-files.",
                "warn")
            return []
        instruction = self._tail_instruction(context.tail)
        prompt = prompts.compaction_predict_files_prompt(
            context.summary, instruction)
        self.console.note("Compaction: predicting files to re-read...", "info")
        self.console.start_thinking("predicting files")
        try:
            response, tool_calls, usage, _ = utils.unpack_llm_result(
                self._call_llm(
                    "compaction_predict_files",
                    [{"role": "user", "content": prompt}],
                    max_tokens=1024,
                    temperature=0.0,
                    model=self.model,
                    server_url=self.server_url,
                    tools=read_tools,
                    api_key=self.api_key,
                    timeout=self.args.llm_timeout,
                    console=self.console,
                ))
        except Exception as exc:
            self.console.note(
                f"Could not predict files after compaction: {exc}", "warn")
            return []
        finally:
            self.console.stop_thinking()

        # Bill the prediction to the segment being closed; _bill_compaction
        # folds the delta into the session total before the rollover zeroes it.
        accumulate_usage(self.token_stats, usage)
        calls = []
        for call in tool_calls or ():
            if not isinstance(call, dict):
                continue
            name = (call.get("function") or {}).get("name")
            if name in read_only:
                calls.append(call)
        calls = calls[:compaction_mod.MAX_PREDICTED_FILE_CALLS]
        if not calls:
            self.console.note(
                "Compaction: the model did not request any files to re-read.",
                "info")
            return []

        self.token_stats["tool_calls"] += len(calls)
        assistant = {"role": "assistant", "content": response or "",
                     "tool_calls": calls}
        predicted = [assistant]
        saved_messages = self.messages
        saved_suppress = self._suppress_message_events
        try:
            self.messages = predicted
            self._suppress_message_events = True
            self._run_tool_calls(calls)
        except Exception as exc:  # noqa: BLE001 - fall back to the summary
            self.console.note(
                f"Could not run predicted file reads: {exc}", "warn")
            return []
        finally:
            self.messages = saved_messages
            self._suppress_message_events = saved_suppress
        self.console.note(
            f"Compaction: re-read {len(calls)} predicted file call(s).", "info")
        return compaction_mod.cap_messages(predicted)

    def _predict_compaction_messages(self, context):
        """Run ``predict-messages``: summary + the messages worth keeping."""
        prompt = prompts.compaction_keep_prompt(context.messages, context.summary)
        self.console.note("Compaction: predicting messages to keep...", "info")
        self.console.start_thinking("predicting messages")
        try:
            response, _, usage, _ = utils.unpack_llm_result(
                self._call_llm(
                    "compaction_predict_messages",
                    [{"role": "user", "content": prompt}],
                    max_tokens=256,
                    temperature=0.0,
                    model=self.model,
                    server_url=self.server_url,
                    api_key=self.api_key,
                    timeout=self.args.llm_timeout,
                    console=self.console,
                ))
        except Exception as exc:
            self.console.note(
                f"Could not predict messages after compaction: {exc}", "warn")
            return []
        finally:
            self.console.stop_thinking()

        accumulate_usage(self.token_stats, usage)
        indexes = compaction_mod.parse_keep_indexes(response)
        preserved = {id(message) for message in self._persistent_messages}
        exclude = {index for index, message in enumerate(context.messages)
                   if (not isinstance(message, dict)
                       or message.get("role") == "system"
                       or _is_loop_injected(message)
                       or id(message) in preserved)}
        kept = compaction_mod.select_messages(
            context.messages, indexes, tail=context.tail, exclude=exclude)
        if not kept:
            self.console.note(
                "Compaction: no original messages were kept.", "info")
            return []
        self.console.note(
            f"Compaction: kept {plural(len(kept), 'original message')}.", "info")
        return compaction_mod.cap_messages(kept)

    def _is_report_file(self, name, tool_params):
        """Whether a write targets this session's own sub-agent report.md.

        A sub-agent writes its report.md under the parent's cache dir, which
        normally sits outside --allowed-dir. This exempts that single, known file
        so the sub-agent can actually write it (otherwise the sandbox would block
        the write and the parent would never receive the report). Scoped tightly:
        only when this is a child session (report_path set), only the file tools
        (read_file / write_file / edit), and only when the resolved path is
        exactly the report file.
        """
        if not self.report_path or name not in ("read_file", "write_file", "edit"):
            return False
        path = tool_params.get("file_path", "")
        if not path:
            return False
        try:
            return os.path.realpath(path) == os.path.realpath(self.report_path)
        except (ValueError, TypeError):
            return False

    # -- interactive input -------------------------------------------------

    def _read_user_line(self):
        """Read one turn from the user. Returns the text to send, or None to quit.

        An empty (blank) line is not a real instruction, so it is ignored and the
        user is asked again rather than sending an empty turn to the model.
        """
        if self.background_mode:
            # Nothing may block on input in an unattended session: report EOF so
            # any loop that reaches here unwinds instead of hanging.
            return None

        # A loop, not recursion: holding Enter used to recurse once per blank
        # line, so a long run of empty input could exhaust the interpreter stack.
        while True:
            if not self.tui_active:
                self.console.short_divider()

            if self.tui_active:
                prompt = ""
            else:
                prompt = (self.console.style("You › ", bold=True, fg="cyan")
                          if self.tui else
                          self.console.style("You:", bold=True, fg="cyan") + " ")
            user_input = self.console.read_line(
                prompt, multiline=True, tui=self.tui)

            # EOF / Ctrl-C at the prompt: the caller treats None as "quit", so it
            # must not be dereferenced here (a piped or closed stdin would
            # otherwise crash the loop instead of exiting cleanly).
            if user_input is None:
                return None
            if user_input.strip():
                return user_input
            self.console.note("No input. (Type /help for commands, /quit to exit.)", "warn")

    def _handle_command(self, user_input):
        """Handle an interactive slash command before it reaches the LLM.

        Supported:
          /history           list the high-level recorder (turn number, what
                             happened, and which history_{n}.json + index)
          /history <n>       show the full messages recorded for turn <n>
          /history last      ...for the most recent turn
          /reset [<n>|last]  rewind the conversation to the end of turn <n>
                             (a bare /reset only re-saves the current state;
                             see _do_reset)
          /plan              show the current goal + plan the loop maintains
                             (plan mode only)
          /context           show how the context window is used, by category
                             (tokens and percentages)
          /compact           compact the history now (same rollover the loop
                             does when the context window fills)
          /background [id]   show what the loop is doing and the background
                             tasks (or the output of one task)
          /expand [n]        show the full detail of the nth most recent tool
                             call (default: the last one)
          /skip-plan <text>  send <text> without generating or reviewing a plan
          /clear             clear the screen (keeps the conversation)
          /help              show the command help

        Returns True when the input was a recognised command and was fully
        handled, so the caller re-prompts instead of sending it to the model.
        Unknown slash commands print a note and are swallowed (also True).
        """
        stripped = user_input.strip()
        if not stripped.startswith("/"):
            return False
        parts = stripped[1:].split(None, 1)
        cmd, arg = parts[0].lower(), parts[1] if len(parts) > 1 else ""

        if cmd == "history":
            if arg:
                self._inspect_history(arg)
            else:
                self._show_history()
            return True
        if cmd in ("reset", "rewind"):
            self._do_reset(arg)
            return True
        if cmd == "help":
            print_help(self.args, console=self.console)
            return True
        if cmd in self.CLEAR_COMMANDS:
            self._clear_and_show_last()
            return True
        if cmd == "plan":
            self._show_plan()
            return True
        if cmd == "context":
            self._show_context()
            return True
        if cmd == "compact":
            self._compact_now()
            return True
        if cmd == "skills":
            self._show_skills()
            return True
        if cmd in ("background", "bg", "tasks"):
            self._show_background(arg)
            return True
        if cmd in ("expand", "tool"):
            self.console.expand_tool(arg or 1)
            return True
        if cmd in ("skip-plan", "skip_plan", "skipplan"):
            self._run_skipped_plan(arg)
            return True
        if cmd == "image":
            self._handle_image_command(arg)
            return True
        if cmd == "todo":
            self._show_todos(arg)
            return True
        if cmd == "settings":
            self._handle_settings_command(arg)
            return True
        self.console.note(f"Unknown command {stripped!r}. Try /help.", "warn")
        return True

    def _compact_now(self):
        """``/compact``: roll the history over now, whatever the budget says.

        Same rollover the loop performs when the context window fills (summary
        or checkpoint by the active strategy, a fresh history segment, the plan
        re-injected), just triggered on demand instead of by token pressure.
        """
        if len(self.messages) <= 2:
            self.console.note("Nothing to compact yet.", "info")
            return
        before = self._projected_input_tokens()
        did = self._rollover_history(force=True)
        if not did:
            self.console.note("Nothing to compact yet.", "info")
            return
        self._persist()
        after = self._projected_input_tokens()
        self.console.note(
            f"Compacted the history: {before:,} -> {after:,} estimated tokens "
            f"(history_{self.history_index}.json).", "ok")

    def _skills_snapshot(self):
        """Return metadata for the skills on disk for this session.

        Always scanned, even when --skills is off: a skill the agent (or the
        user) wrote is real state and a client should be able to show it. The
        flag decides whether the agent may *use* skills, not whether they are
        visible.
        """
        try:
            return skills.available_skills(self.allowed_dir)
        except Exception:
            return []

    def _show_skills(self):
        """Show the .mini skills available to this session."""
        if not getattr(self, "enable_skills", False):
            self.console.emit(self.console.style(
                "Skills are disabled for this session (enable --skills / "
                "the enable-skills setting).", dim=True, fg="cyan"))
            return
        available = self._skills_snapshot()
        self.console.rule("skills", fg="cyan")
        if not available:
            self.console.emit("No skills yet. Use create_skill to add one.")
        else:
            for item in available:
                scripts = item.get("scripts") or []
                suffix = f" [scripts: {', '.join(scripts)}]" if scripts else ""
                description = item.get("description") or "(no description)"
                self.console.emit(
                    f"- {item.get('name')}: {description}{suffix}")
        self.console.rule(char="═", fg="cyan")

    def _show_todos(self, arg):
        """Show or clear the dynamic todo list."""
        if self.todo_store is None:
            self.console.note(
                "Dynamic todo tracking is off (--dynamic-todo-tracking).",
                "info")
            return
        if (arg or "").strip().lower() in ("clear", "reset"):
            self.todo_store.replace([])
            self.console.note("Todo list cleared.", "info")
            return
        self.console.rule("todo", fg="cyan")
        for line in self.todo_store.render().splitlines():
            self.console.emit(line)
        self.console.rule(char="═", fg="cyan")

    def _handle_image_command(self, arg):
        """Stage an image for the next user message (``/image PATH``)."""
        arg = (arg or "").strip().strip("'\"")
        if not arg:
            self.console.note(
                "Usage: /image PATH (PNG/JPEG/WEBP/GIF), or /image clear.",
                "warn")
            return
        if arg.lower() == "clear":
            self._pending_images = []
            self.console.note("Pending images cleared.", "info")
            return
        try:
            ref = media.stage_image(arg, self.session_dir)
        except (OSError, ValueError) as exc:
            self.console.note(f"Could not attach image: {exc}", "error")
            return
        self._pending_images.append(ref)
        self.console.note(
            f"Image staged for the next message: {ref['name']} "
            f"({ref['mime']}, {ref['bytes']} bytes).", "ok")

    def _attach_image_from_read(self, path):
        """Prepare an image read by the agent's ``read_file`` tool.

        Returns ``(tool_text, ref)``; the caller appends the tool result first
        and then the user content block, because OpenAI-style tool messages are
        text-only.
        """
        ref = media.stage_image(path, self.session_dir)
        text = (f"Image read from {path}; it is attached in the next message "
                f"so you can inspect it.")
        return text, ref

    # -- settings ---------------------------------------------------------

    def _settings_lines(self):
        rows = self.settings.rows()
        lines = ["Settings:"]
        group_seen = None
        for row in rows:
            group = row.get("group", "Other")
            if group != group_seen:
                group_seen = group
                lines.append(f"  {group}:")
            mutable = "" if row["mutable"] else "  [immutable]"
            cache = f"  cache:{row['cache']}" if row["cache"] != "none" else ""
            lines.append(f"  {row['number']:2}. {row['name']:22} "
                         f"{row.get('display', row['value']):28}"
                         f"{cache}{mutable}")
        lines.append("  Immutable / session:")
        for name, description in settings_mod.IMMUTABLE:
            lines.append(f"     {name:22} (cannot change: {description})")
        return lines

    def _read_setting_value(self, name):
        """Read one setting's new value; ``None`` means "go back"."""
        spec = settings_mod.BY_NAME.get(name) or settings_mod.BY_NAME.get(
            settings_mod.ALIASES.get(name, ""))
        row = next((item for item in self.settings.rows()
                    if item["name"] == name), None)
        current = row["value"] if row else ""
        current_label = row.get("display", current) if row else ""
        if name == "api-key":
            # A focused, masked sub-window in the TUI; getpass on the plain
            # console. Both accept ``exit`` to go back.
            key = self.console.settings_secret(
                "api-key", current=current, current_label=current_label)
            key = "" if key is None else key.strip()
            if key.lower() == "exit":
                return None
            if not key:
                return ""
            keep = "No — keep it in memory for this session only"
            write = "Yes — write it to settings.json (mode 0600)"
            answer = self.console.settings_choose(
                "Store this API key?", [keep, write], current=keep)
            if answer is None:
                return None
            self.settings.persist_api_key = answer == write
            return key
        if spec is not None and spec.kind in ("bool", "choice"):
            options = (["on", "off"] if spec.kind == "bool"
                       else list(spec.choices))
            value = self.console.settings_choose(
                name, options, current=current,
                current_label=current_label)
            return None if value is None else str(value)
        value = self.console.settings_edit(
            name, current=current,
            choices=spec.choices if spec is not None else (),
            current_label=current_label)
        if value is None:
            return None
        text = value.strip()
        return None if text.lower() == "exit" else text

    def _ensure_key_for_current_model(self, stage=False):
        """Load/ask for and validate the key after a model/url selection."""
        provider = settings_mod.provider_name(self.settings)
        key, env, _persisted = self.settings.key_for()
        if (key or env
                or (self.settings.api_key and self.settings.key_entered)):
            before = (self.settings.api_key, self.settings.api_key_env)
            settings_mod._validate_key(self.console, self.settings, provider)
            after = (self.settings.api_key, self.settings.api_key_env)
            if not stage and after != before:
                # _validate_key prompted for a replacement (or cleared a
                # rejected key); apply that result to the runtime.
                self._apply_settings(
                    {"api-key": after[0]}, confirm_cache=False,
                    announce=False)
            return
        if provider == "localhost":
            return
        key_text = self._read_setting_value("api-key")
        if not key_text:
            return
        self._apply_settings({"api-key": key_text}, confirm_cache=False,
                             announce=False, stage=stage)
        applied = self.settings.api_key
        settings_mod._validate_key(self.console, self.settings, provider)
        if not stage and self.settings.api_key != applied:
            self._apply_settings(
                {"api-key": self.settings.api_key}, confirm_cache=False,
                announce=False)

    def _change_setting_inline(self, row, value, rows):
        """Stage a left/right settings change and refresh the visible table."""
        if not self._apply_settings({row["name"]: value},
                                    confirm_cache=False, announce=False,
                                    stage=True):
            return False
        rows[:] = self.settings.rows()
        return True

    def _snapshot_settings(self):
        """Capture the values needed to cancel a staged settings edit."""
        return (dict(self.settings.values), self.settings.api_key,
                self.settings.api_key_env, self.settings.persist_api_key,
                dict(self.settings.api_keys),
                dict(self.settings.api_key_envs),
                set(self.settings.persisted_key_ids),
                self.settings.key_entered, self.settings.key_asked)

    def _restore_settings(self, snapshot):
        (values, api_key, api_key_env, persist_api_key, api_keys,
         api_key_envs, persisted_key_ids, key_entered, key_asked) = snapshot
        self.settings.values = dict(values)
        self.settings.api_key = api_key
        self.settings.api_key_env = api_key_env
        self.settings.persist_api_key = persist_api_key
        self.settings.api_keys = dict(api_keys)
        self.settings.api_key_envs = dict(api_key_envs)
        self.settings.persisted_key_ids = set(persisted_key_ids)
        self.settings.key_entered = key_entered
        self.settings.key_asked = key_asked

    def _commit_staged_settings(self, snapshot):
        """Apply all staged changes to the runtime and persist them."""
        (values, api_key, api_key_env, persist_api_key, _api_keys,
         _api_key_envs, _persisted_key_ids, _key_entered,
         _key_asked) = snapshot
        parsed = []
        for spec in settings_mod.SPECS:
            if spec.attr == "api_key":
                if (self.settings.api_key != api_key
                        or self.settings.persist_api_key != persist_api_key
                        or self.settings.api_key_env != api_key_env):
                    parsed.append((spec, self.settings.api_key))
                continue
            value = self.settings.values.get(spec.attr, spec.default)
            if value != values.get(spec.attr):
                parsed.append((spec, value))
        if not parsed:
            self._save_settings()
            return True
        return self._apply_parsed_settings(
            parsed, {spec.name for spec, _ in parsed}, announce=False)

    def _apply_settings(self, changes, confirm_cache=True, announce=True,
                        stage=False):
        """Validate and apply (or stage) one or more settings.

        Cache-impacting changes are applied as one transaction, so a batch of
        tool/prompt edits rebuilds the prompt once. ``stage`` keeps the change
        in ``settings.values`` without touching the runtime or the disk; the
        TUI settings menu commits the batch with ``s``.
        """
        parsed = []
        for name, raw in changes.items():
            canonical = settings_mod.BY_NAME.get(name)
            if canonical is None:
                canonical = settings_mod.BY_NAME.get(
                    settings_mod.ALIASES.get(name, ""))
            if canonical is None:
                self.console.note(f"Unknown setting {name!r}.", "warn")
                return False
            if not canonical.mutable:
                self.console.note(f"{canonical.name} cannot be changed.",
                                  "warn")
                return False
            try:
                value = settings_mod.parse_value(canonical, raw)
            except (TypeError, ValueError) as exc:
                self.console.note(f"{canonical.name}: {exc}", "warn")
                return False
            parsed.append((canonical, value))

        if stage:
            for spec, value in parsed:
                if spec.attr == "api_key":
                    self.settings.api_key = value
                    self.settings.key_entered = True
                    self.settings.remember_key()
                else:
                    self.settings.values[spec.attr] = value
            names = {spec.attr for spec, _ in parsed}
            if ("api-key" not in names and names & {"model", "url"}
                    and not self.settings.key_entered):
                # A different model can have its own stored key. If it has
                # none, do not silently keep another model's key; the menu
                # will ask for one. An explicit CLI/env/typed key wins over a
                # stored key for the new model.
                if not self.settings.load_key_for():
                    self.settings.api_key = ""
                    self.settings.api_key_env = ""
                    self.settings.persist_api_key = False
            return True

        cache_effects = {spec.cache for spec, _ in parsed
                         if spec.cache != "none"}
        if confirm_cache and cache_effects:
            answer = self.console.read_line(
                "Changing " + ", ".join(sorted(cache_effects)) +
                " rebuilds the generated system prompt/tool list and "
                "invalidates the LLM prompt cache for the next request. "
                "Apply now? [y/N] ")
            if answer is None or answer.strip().lower() not in ("y", "yes"):
                self.console.note("Settings were not applied.", "warn")
                return False

        return self._apply_parsed_settings(
            parsed, {spec.name for spec, _ in parsed}, announce=announce)

    def _apply_parsed_settings(self, parsed, changed_names=None, announce=True):
        """Apply already-validated values and rebuild what they affect."""
        changed_names = set(changed_names or ())
        cache_effects = {spec.cache for spec, _ in parsed
                         if spec.cache != "none"}
        old_model = self.model
        old_server_url = self.server_url
        old_api_key_present = bool(self.api_key)
        old_snapshot = (self._event_settings_snapshot()
                        if self.event_log is not None else None)
        for spec, value in parsed:
            if spec.attr == "api_key":
                self.settings.api_key = value
                self.settings.key_entered = True
                # persist_api_key is set by _read_setting_value; an inline
                # /settings api-key value is not persisted unless confirmed.
                self.settings.remember_key()
            else:
                self.settings.values[spec.attr] = value
        if ("api-key" not in changed_names and changed_names & {"model", "url"}
                and not self.settings.key_entered):
            # Load the stored key for the newly selected endpoint/model. If
            # there is none, drop a key that belonged to the previous model.
            # An explicit CLI/env/typed key wins over a stored key.
            if not self.settings.load_key_for():
                self.settings.api_key = ""
                self.settings.api_key_env = ""
                self.settings.persist_api_key = False
        self.settings.apply_to_args(self.args)
        self.display_mode = getattr(self.args, "display_mode", "normal")
        if self.display_mode not in ("normal", "verbose", "collapsed"):
            self.display_mode = "normal"
        self.args.display_mode = self.display_mode
        self.args.verbose = self.display_mode == "verbose"
        self.console.display_mode = self.display_mode
        self.console.verbose = self.args.verbose
        self.server_url = str(self.args.url).rstrip("/")
        self.api_key = self.args.api_key or ""
        if self.args.model:
            self.model = self.args.model
        elif old_model and "model" not in changed_names:
            self.model = old_model
        else:
            self.model = self._resolve_model(self.args)

        self.plan_strategy = self.args.plan_strategy or planning.DEFAULT_PLAN_STRATEGY
        if self.plan_strategy not in planning.PLAN_STRATEGIES:
            self.plan_strategy = planning.DEFAULT_PLAN_STRATEGY
        # Plan mode is its own on/off setting; choosing a strategy does not
        # silently enable it (the CLI --plan-strategy implication is handled
        # once at startup, not by every settings edit).
        self.plan_mode = bool(self.args.plan)
        self.allow_nudge = bool(self.args.allow_nudge)
        self.nudge_limit = max(0, int(self.args.nudge_limit))
        self.strict_verify = bool(getattr(self.args, "strict_verify", False))
        self.runtime_strategy = recovery.normalise(
            getattr(self.args, "runtime_strategy",
                    recovery.DEFAULT_RUNTIME_STRATEGY))
        self._reset_runtime_recovery()
        self._runtime_pending_prompt = None
        self._runtime_pending_replan = False
        self.compaction_strategy = self.args.compaction_strategy
        if not compaction_mod.is_strategy(self.compaction_strategy):
            self.compaction_strategy = compaction_mod.DEFAULT_COMPACTION_STRATEGY
        self.scratchpad = bool(self.args.scratchpad)
        self.full_file_access = bool(
            getattr(self.args, "full_file_access", False))
        self.dynamic_todo_tracking = bool(
            getattr(self.args, "dynamic_todo_tracking", False))

        if ("model" in changed_names
                and self.settings.values.get("max_tokens") is None):
            self.args.max_tokens = default_max_output_tokens(self.model)
        self._register_tools(self.args)
        self._prepare_agent_files()
        if getattr(self, "plan_manager", None) is not None:
            goal = getattr(self.plan_manager, "goal", None)
            self.plan_manager = plan_utils.PlanManager(
                self.session_dir, enabled=self.plan_mode, goal=goal)
        self.compaction_budget = compaction_budget(
            model=self.model,
            explicit_limit=getattr(self.args, "max_context_tokens", None),
            max_output_tokens=getattr(self.args, "max_tokens", None),
        )
        if getattr(self, "messages", None) and not self.args.system_prompt:
            # The system prompt is replaced *in place*, so a frozen prompt-cut
            # copy of the old text (keyed by id(message)) would otherwise be
            # sent verbatim to the model for the rest of the session.
            self._prompt_cut_state = {}
            self._last_prompt_cut = None
            self.messages[0]["content"] = self._render_system_prompt()
        elif (announce and cache_effects & {"tools", "prompt"}
              and self.args.system_prompt):
            self.console.note(
                "The custom system prompt is kept verbatim; tool/prompt "
                "changes affect the tool registry only.", "warn")
        self.settings.capture_from_args(self.args)
        self._save_settings()
        if self.tui_active:
            # Permission/shell/planning/model lines live in the static header
            # summary; refresh them after any applied settings change.
            self.console.set_summary(self._tui_header_lines())
        if old_snapshot is not None:
            self._log_settings_change(old_snapshot, old_model, old_server_url,
                                      old_api_key_present)
        if announce:
            self.console.note("Settings updated.", "ok")
        return True

    def _stage_all_preset(self):
        for attr, value in settings_mod.ALL_PRESET.items():
            self.settings.values[attr] = value

    def _stage_super_preset(self):
        for attr, value in settings_mod.SUPER_PRESET.items():
            self.settings.values[attr] = value

    def _apply_super_settings(self):
        self._stage_super_preset()
        parsed = [(spec, self.settings.values.get(spec.attr, spec.default))
                  for spec in settings_mod.SPECS if spec.attr != "api_key"]
        self._apply_parsed_settings(
            parsed, {spec.name for spec, _ in parsed}, announce=False)
        self.console.note("--super preset applied.", "ok")

    def _apply_all_settings(self):
        self._stage_all_preset()
        parsed = [(spec, self.settings.values.get(spec.attr, spec.default))
                  for spec in settings_mod.SPECS if spec.attr != "api_key"]
        self._apply_parsed_settings(
            parsed, {spec.name for spec, _ in parsed}, announce=False)
        self.console.note("--all preset applied.", "ok")

    def _apply_default_settings(self):
        """Reset ordinary settings to defaults, keeping the API key."""
        self.settings.reset_to_defaults()
        parsed = [(spec, self.settings.values.get(spec.attr, spec.default))
                  for spec in settings_mod.SPECS if spec.attr != "api_key"]
        self._apply_parsed_settings(
            parsed, {spec.name for spec, _ in parsed}, announce=False)
        self.console.note("Settings reset to defaults (API key kept).", "ok")

    def _adopt_settings(self, settings):
        """Replace the session's settings and rebuild everything they affect.

        Called only after the resume/new-session decision: startup runs with
        CLI/environment/defaults so it cannot print or prompt with stale
        previous-session settings.
        """
        self.settings = settings
        parsed = [(spec, settings.values.get(spec.attr, spec.default))
                  for spec in settings_mod.SPECS if spec.attr != "api_key"]
        if parsed:
            self._apply_parsed_settings(
                parsed, {spec.name for spec, _ in parsed}, announce=False)
        else:
            settings.apply_to_args(self.args)
            self._save_settings()
        return settings

    def _handle_settings_command(self, arg):
        arg = (arg or "").strip()
        preset = arg.lower()
        tui_preset = preset in ("all", "a", "default", "def", "super")
        if ((not arg or tui_preset) and self.tui_active
                and hasattr(self.console, "settings_pick")):
            immutable = [f"{name}: cannot change ({desc})"
                         for name, desc in settings_mod.IMMUTABLE]
            snapshot = self._snapshot_settings()
            state = {"dirty": False}
            selected = 0
            if preset in ("default", "def"):
                # Stage defaults so the user can review/save or cancel them.
                self.settings.reset_to_defaults()
                state["dirty"] = True
            elif preset in ("all", "a"):
                # Stage the same feature flags as the CLI --all preset.
                self._stage_all_preset()
            elif preset == "super":
                self._stage_super_preset()
                state["dirty"] = True

            def stage_change(row, value, rows):
                if not self._change_setting_inline(row, value, rows):
                    return False
                state["dirty"] = True
                return True

            def defaults(rows):
                self.settings.reset_to_defaults()
                state["dirty"] = True
                rows[:] = self.settings.rows()
                self.console.note(
                    "Defaults staged (API key kept); press s to save.", "info")

            def all_preset(rows):
                self._stage_all_preset()
                state["dirty"] = True
                rows[:] = self.settings.rows()
                self.console.note(
                    "--all preset staged; press s to save.", "info")

            def super_preset(rows):
                self._stage_super_preset()
                state["dirty"] = True
                rows[:] = self.settings.rows()
                self.console.note(
                    "--super preset staged; press s to save.", "info")

            def save(rows):
                nonlocal snapshot
                if not self._commit_staged_settings(snapshot):
                    self.console.note("Could not save settings.", "error")
                    return
                state["dirty"] = False
                # Later cancels must restore to the last *saved* state, not
                # to the state that existed when the menu first opened.
                snapshot = self._snapshot_settings()
                rows[:] = self.settings.rows()
                self.console.note("Settings saved.", "ok")

            while True:
                row = self.console.settings_pick(
                    self.settings.rows(), immutable, selected=selected,
                    on_change=stage_change, on_save=save,
                    dirty=lambda: state["dirty"], on_defaults=defaults,
                    on_all=all_preset, on_super=super_preset)
                if row is None:
                    if not state["dirty"]:
                        return
                    choice = self.console.settings_choose(
                        "Unsaved settings",
                        ["Save and quit", "Cancel changes and quit"],
                        current="Save and quit")
                    if choice is None:
                        # Esc/exit from the prompt: stay in the menu.
                        continue
                    if choice == "Save and quit":
                        if self._commit_staged_settings(snapshot):
                            return
                        continue
                    self._restore_settings(snapshot)
                    return
                selected = max(0, row["number"] - 1)
                if not row["mutable"]:
                    self.console.note(f"{row['name']} cannot be changed.",
                                      "warn")
                    continue
                raw = self._read_setting_value(row["name"])
                if raw is None or raw == "":
                    continue
                if not self._apply_settings({row["name"]: raw},
                                            confirm_cache=False,
                                            announce=False, stage=True):
                    continue
                state["dirty"] = True
                if row["name"] in ("model", "url"):
                    self._ensure_key_for_current_model(stage=True)
            return
        if preset in ("default", "def"):
            self._apply_default_settings()
            return
        if preset in ("all", "a"):
            self._apply_all_settings()
            return
        if preset == "super":
            self._apply_super_settings()
            return
        if not arg:
            for line in self._settings_lines():
                self.console.emit(line)
            self.console.emit(
                "Use /settings <number|name> <value> or type it at the "
                "settings prompt. Type q to leave; cache-impacting values "
                "are staged until 'apply'.")
            pending = {}
            while True:
                line = self.console.read_line("settings> ")
                if line is None:
                    return
                text = line.strip()
                if not text:
                    continue
                if text.lower() in ("q", "quit", "exit"):
                    if pending:
                        self.console.note("Pending settings discarded.", "warn")
                    return
                if text.lower() == "apply":
                    if pending:
                        self._apply_settings(pending)
                        pending = {}
                    continue
                parts = text.split(None, 1)
                key = parts[0]
                if key.isdigit():
                    try:
                        row = self.settings.by_number(key)
                    except (ValueError, TypeError) as exc:
                        self.console.note(str(exc), "warn")
                        continue
                    key = row["name"]
                raw = parts[1] if len(parts) > 1 else None
                spec = settings_mod.BY_NAME.get(key) or settings_mod.BY_NAME.get(
                    settings_mod.ALIASES.get(key, ""))
                if spec is None:
                    self.console.note(f"Unknown setting {key!r}.", "warn")
                    continue
                if not spec.mutable:
                    self.console.note(f"{spec.name} cannot be changed.", "warn")
                    continue
                if raw is None:
                    raw = self._read_setting_value(spec.name)
                if raw is None or raw == "":
                    continue
                if spec.cache != "none":
                    pending[spec.name] = raw
                    self.console.note(
                        f"{spec.name} staged (cache: {spec.cache}); type "
                        f"'apply' to commit.", "info")
                else:
                    self._apply_settings({spec.name: raw}, confirm_cache=False)
            return

        parts = arg.split(None, 1)
        key = parts[0]
        if key.isdigit():
            try:
                key = self.settings.by_number(key)["name"]
            except (ValueError, TypeError) as exc:
                self.console.note(str(exc), "warn")
                return
        raw = parts[1] if len(parts) > 1 else None
        spec = settings_mod.BY_NAME.get(key) or settings_mod.BY_NAME.get(
            settings_mod.ALIASES.get(key, ""))
        if spec is None:
            self.console.note(f"Unknown setting {key!r}.", "warn")
            return
        if not spec.mutable:
            self.console.note(f"{spec.name} cannot be changed.", "warn")
            return
        if raw is None:
            raw = self._read_setting_value(spec.name)
        if raw is None or raw == "":
            return
        self._apply_settings({spec.name: raw}, confirm_cache=True)
        if spec.name in ("model", "url"):
            self._ensure_key_for_current_model(stage=False)

    def _run_skipped_plan(self, prompt):
        """Handle ``/skip-plan PROMPT``: run the prompt without planning it."""
        prompt = (prompt or "").strip()
        if not prompt:
            self.console.note(
                "Usage: /skip-plan <prompt> (sends the prompt without generating "
                "or reviewing a plan).", "warn")
            return
        if not self.plan_mode:
            self.console.note(
                "Plan mode is not enabled; sending the prompt normally.", "warn")
        self.console.turn("You", prompt, accent="cyan")
        self._run_turn(prompt, skip_plan=True)

    def _do_reset(self, arg):
        """Rewind the conversation to the end of a recorded turn.

        ``/reset <n>`` and ``/reset last`` are *explicit* rewinds: they truncate
        the transcript to the end of that turn and drop everything recorded after
        it. A bare ``/reset`` is the cautious variant -- it never truncates: when
        the transcript really ends at the last recorded turn it just reports
        "Already at turn N", and when unrecorded messages follow that turn it
        *warns* instead of destroying them, because the user never asked for a
        specific turn. Forcing the rewind is one explicit command away:
        ``/reset <n>``.
        """
        resolved = self._resolve_turn_record(arg)
        if resolved is None:
            return
        position, record = resolved
        explicit = bool((arg or "").strip())

        if not explicit and self._transcript_ends_at(record):
            self.console.note(
                f"Already at turn {position + 1} (the last recorded turn); "
                f"nothing to rewind. Use /reset <n> to rewind to an earlier turn.",
                "ok")
            return
        self._reset_history(position + 1, record, force=explicit)

    def _transcript_ends_at(self, record):
        """Whether the live transcript is exactly the state recorded for a turn.

        That is true when the session is still on the record's segment and its
        last message is the one the record points at -- i.e. a bare ``/reset``
        has nothing left to drop.
        """
        return (_safe_int(record.get("history_file"), -1) == self.history_index
                and len(self.messages) == _safe_int(record.get("index"), -1) + 1)

    def _show_plan(self):
        """Show the current plan/goal the loop maintains (``/plan`` command).

        Plan mode keeps two human-readable tracking files in the session
        directory (CURRENT_GOAL.md / CURRENT_PLAN.md) that the loop -- not the
        agent -- author. Those files live outside ``--allowed-dir``, so the
        model has no tool to read them back; the simplest way for the user to
        inspect progress is this command, which renders the goal, the current
        plan and the last completion review as one box, matching how
        ``/history`` shows the transcript. A no-op (just a note) when --plan is
        off, since the manager has nothing to read.
        """
        if not self.plan_mode:
            self.console.note("Plan mode is not enabled (--plan).", "warn")
            return
        if self.plan_strategy == planning.OPEN_PLAN:
            path = agent_files.open_plan_path(self.allowed_dir)
            content = agent_files.read_text(path) or "(the plan document is empty)"
            status = (f"# Agent plan ({path})\n\n{content.strip()}\n\n"
                      f"# Current goal\n\n"
                      f"{(self.plan_manager.goal or '(no goal set)').strip()}")
        else:
            status = self.plan_manager.read_current_status()
        if status is None:
            self.console.note("No plan information available for this session.", "warn")
            return
        self.console.rule(title="Plan", char="═", fg="cyan")
        self.console.status_box(
            status.splitlines(),
            title="Current goal + plan",
            fg="green",
            dim=True,
        )

    def _show_context(self):
        """Show how the context window is currently used (``/context``).

        The transcript is split into the categories that explain most of the
        weight -- system prompt, user / assistant messages, tool-call arguments,
        tool outputs, thinking-mode reasoning -- with the fixed request overhead
        as its own row. Each row reports estimated tokens and two percentages:
        of the whole context window, and of the current transcript (so the rows
        add up to 100%). The total is reconciled with the same projection the
        context bar uses; any extra the server-side request adds (tool schemas)
        lands in the overhead row.
        """
        try:
            projected = self._projected_input_tokens()
        except Exception:
            projected = None
        breakdown, total = tokens_mod.reconciled_context_breakdown(
            self.messages, projected or 0)

        window = self.compaction_budget.context_window
        limit = self.compaction_budget.token_limit

        def percent(value, base):
            return (100.0 * value / base) if base else 0.0

        used_pct = percent(total, window)
        limit_pct = percent(limit, window)
        lines = [
            f"Context window : {window:>12,} tokens",
            f"Used (estimate): {total:>12,} tokens  ({used_pct:>5.1f}% of window)",
            f"Compaction at  : {limit:>12,} tokens  ({limit_pct:>5.1f}% of window)",
            "",
        ]
        cut = self.prompt_cut_snapshot()
        if cut:
            if "estimated_after" in cut:
                lines.insert(3, (
                    f"Prompt cut     : {cut['budget']:>12,} tokens  "
                    f"({cut['mode']}; last request "
                    f"{cut['estimated_before']:,} -> {cut['estimated_after']:,}, "
                    f"saved {cut['saved_tokens']:,}; "
                    f"{cut['clipped_messages']} clipped message(s))"))
            else:
                lines.insert(3, (
                    f"Prompt cut     : {cut['budget']:>12,} tokens  "
                    f"({cut['mode']})"))
        rows = [(label, value) for label, value in breakdown.items() if value > 0]
        if rows:
            lines.append(f"{'category':<22} {'tokens':>10}  {'% window':>8}  {'% used':>8}")
            lines.append("-" * 22 + " " + "-" * 10 + "  " + "-" * 8 + "  " + "-" * 8)
            for label, value in rows:
                lines.append(
                    f"{label:<22} {value:>10,}  "
                    f"{percent(value, window):>8.1f}%  "
                    f"{percent(value, total):>8.1f}%")
        else:
            lines.append("The transcript is empty.")

        self.console.rule(title="Context", char="═", fg="cyan")
        self.console.status_box(lines, title="Context usage",
                                fg="green", dim=True)

    def _show_background(self, arg=""):
        """Show background tasks and the foreground activity (``/background``).

        ``/background`` renders a table of tasks; ``/background bg-1`` renders
        that task's state and output tail. The foreground line is the loop's
        last/current blocking step (LLM call, tool, plan, ...). Because the
        loop is synchronous this is read between steps, but it tells the user
        what the LLM was waiting on for the last operation.
        """
        requested = (arg or "").strip()
        self.console.rule(title="Background", char="═", fg="cyan")
        if requested:
            snapshot = self.background_tasks.get(requested)
            if snapshot is None:
                self.console.note(
                    f"No background task {requested!r}. Use /background to list them.",
                    "warn")
                return
            snapshot = snapshot.snapshot()
            lines = [
                f"id       : {snapshot['id']}",
                f"kind     : {snapshot['kind']}",
                f"status   : {snapshot['status']}",
                f"age      : {snapshot['age_seconds']:.1f}s",
                f"label    : {oneline(snapshot['label'], 100)}",
                f"pid      : {snapshot['pid'] if snapshot['pid'] is not None else '-'}",
                f"exit code: {snapshot['exit_code'] if snapshot['exit_code'] is not None else '-'}",
                f"log file : {snapshot['log_path']}",
            ]
            if snapshot.get("result"):
                lines += ["", "result:", oneline(snapshot["result"], 400)]
            if snapshot.get("error"):
                lines += ["", "error:", oneline(snapshot["error"], 400)]
            output = self.background_tasks.tail(requested, 60)
            if output:
                lines += ["", "output (tail):"]
                lines.extend(output.rstrip().splitlines())
            self.console.status_box(
                lines, title=f"Background task {snapshot['id']}",
                fg="cyan", dim=True)
            return

        lines = [f"Foreground : {self._activity_summary()}", ""]
        snapshots = self.background_tasks.list()
        if not snapshots:
            lines.append("Background : none")
        else:
            running = sum(1 for item in snapshots
                          if item["status"] in ("running", "cancelling"))
            lines.append(f"Background : {running} running, {len(snapshots)} total")
            lines.append(
                f"  {'id':<6} {'state':<10} {'age':>7}  {'kind':<8} label")
            for item in snapshots:
                lines.append(
                    f"  {item['id']:<6} {item['status']:<10} "
                    f"{item['age_seconds']:>6.1f}s  {item['kind']:<8} "
                    f"{oneline(item['label'], 48)}")
            lines.append("")
            lines.append("Use /background <id> for the output tail.")
        self.console.status_box(lines, title="Background tasks",
                                fg="cyan", dim=True)

    def _clear_and_show_last(self):
        """Handle /clear: dismiss transient output and re-orient the view.

        The conversation itself is unchanged. In the fixed TUI this behaves
        like Escape in command mode: it closes command output, returns a
        scrolled view to the bottom, and drops info/warning notices, while the
        core conversation stays on screen. The scrolling console clears the
        terminal and re-prints the last turn instead.
        """
        self.console.clear_screen()
        if self.tui_active:
            # The TUI keeps the conversation visible; do not re-print it.
            return
        last_role = last_text = None
        for m in reversed(self.messages):
            role = m.get("role")
            content = media.content_text(m.get("content"))
            if role == "assistant" and not m.get("tool_calls") and content:
                last_role, last_text = "Assistant", content
                break
            if role == "user" and content:
                last_role, last_text = "You", content
                break
        if last_role is not None:
            self.console.divider()
            accent = "green" if last_role == "Assistant" else "cyan"
            self.console.turn(last_role, last_text, accent=accent)

    # -- tool execution ----------------------------------------------------

    def _reset_runtime_recovery(self):
        """Forget the current consecutive-failure streak (not the prompt cap)."""
        self._runtime_fail_key = None
        self._runtime_fail_key_count = 0
        self._runtime_fail_tool = None
        self._runtime_fail_tool_count = 0

    def _note_tool_outcome(self, name, params, result):
        """Track consecutive tool failures for the runtime strategy.

        A success is progress and resets the streak. A failure counts towards
        two streaks: the *same call* (tool + normalised arguments) and the same
        *tool* with different arguments. Either reaching three triggers one
        recovery prompt, at most ``MAX_PROMPTS_PER_TURN`` times per turn.
        """
        if self.runtime_strategy == recovery.NORMAL:
            return
        if not recovery.tool_result_failed(result):
            self._reset_runtime_recovery()
            return

        key = recovery.approach_key(name, params)
        if key == self._runtime_fail_key:
            self._runtime_fail_key_count += 1
        else:
            self._runtime_fail_key = key
            self._runtime_fail_key_count = 1
        if name == self._runtime_fail_tool:
            self._runtime_fail_tool_count += 1
        else:
            self._runtime_fail_tool = name
            self._runtime_fail_tool_count = 1

        if (self._runtime_prompts_this_turn
                >= recovery.MAX_PROMPTS_PER_TURN):
            return
        same_call = (self._runtime_fail_key_count
                     >= recovery.FAILURE_THRESHOLD)
        same_tool = (self._runtime_fail_tool_count
                     >= recovery.FAILURE_THRESHOLD)
        if not (same_call or same_tool):
            return

        attempts = max(self._runtime_fail_key_count,
                       self._runtime_fail_tool_count)
        can_search = any(
            tool_name in getattr(self, "tools_dict", {})
            for tool_name in ("web_search", "read_website"))
        self._runtime_pending_prompt = recovery.recovery_prompt(
            name, attempts, same_call=same_call, result=result,
            can_search=can_search)
        self._runtime_pending_replan = (
            self.runtime_strategy == recovery.PROMPT_CHANGE_PLAN)
        self._runtime_prompts_this_turn += 1
        # Start a new streak after speaking up: the next prompt should describe
        # the next three failures, not keep firing on the same one.
        self._runtime_fail_key = None
        self._runtime_fail_key_count = 0
        self._runtime_fail_tool = None
        self._runtime_fail_tool_count = 0

    def _inject_runtime_recovery(self):
        """Append the pending recovery prompt (and re-plan when configured).

        Called after a whole tool batch so a batch with several calls produces
        one message, not one per call.
        """
        prompt = self._runtime_pending_prompt
        if not prompt:
            return
        self._runtime_pending_prompt = None
        self.console.note(
            "Repeated failed tool use; prompting a change of approach.", "warn")
        self._append_message({"role": "user", "content": prompt}, "recovery")
        if self._runtime_pending_replan:
            self._runtime_pending_replan = False
            self._generate_recovery_plan()

    def _generate_recovery_plan(self):
        """Start a fresh planning session after repeated failures."""
        goal = (getattr(self.plan_manager, "goal", "")
                or getattr(self, "_turn_goal", ""))
        if not str(goal or "").strip():
            self.console.note(
                "No current goal is recorded; skipping the recovery plan.",
                "warn")
            return
        self.console.note(
            "Starting a fresh plan after repeated failed attempts.", "info")
        self._generate_plan_and_inject(goal, recovery=True)

    def _repair_dangling_tool_calls(self, messages=None):
        """Make every assistant tool_calls batch followed by its tool results.

        Interrupted turns (cancel, protocol disconnect, unexpected exception) can
        leave an assistant ``tool_calls`` message without one or more matching
        tool messages. OpenAI-compatible servers reject such a transcript on the
        next request, so missing results get deterministic synthetic tool
        messages and orphan/duplicate tool messages are dropped. Returns True
        when *messages* was modified.
        """
        target = self.messages if messages is None else messages
        if not isinstance(target, list) or not target:
            return False
        repaired = []
        changed = False
        index = 0
        while index < len(target):
            message = target[index]
            if not isinstance(message, dict):
                repaired.append(message)
                index += 1
                continue
            role = message.get("role")
            if role == "tool":
                # Orphan tool message: its assistant tool_calls batch is gone.
                changed = True
                index += 1
                continue
            if not (role == "assistant" and message.get("tool_calls")):
                repaired.append(message)
                index += 1
                continue
            calls = message.get("tool_calls") or []
            call_ids = []
            normalized_calls = []
            assistant_changed = False
            for position, call in enumerate(calls):
                if not isinstance(call, dict):
                    assistant_changed = True
                    continue
                item = dict(call)
                call_id = str(item.get("id") or "").strip()
                if not call_id:
                    call_id = f"call_repaired_{index}_{position}"
                    item["id"] = call_id
                    assistant_changed = True
                call_ids.append(call_id)
                normalized_calls.append(item)
            assistant_message = message
            if assistant_changed:
                assistant_message = dict(message)
                assistant_message["tool_calls"] = normalized_calls
                changed = True
            cursor = index + 1
            existing = {}
            while (cursor < len(target) and isinstance(target[cursor], dict)
                   and target[cursor].get("role") == "tool"):
                tool_message = target[cursor]
                tool_id = str(tool_message.get("tool_call_id") or "").strip()
                if tool_id in call_ids and tool_id not in existing:
                    existing[tool_id] = tool_message
                else:
                    changed = True
                cursor += 1
            repaired.append(assistant_message)
            for call_id in call_ids:
                if call_id in existing:
                    repaired.append(existing[call_id])
                else:
                    repaired.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": ("Error: previous tool call was interrupted "
                                    "before a result was recorded."),
                    })
                    changed = True
            index = cursor
        if changed:
            previous = target[:]
            target[:] = repaired
            if target is getattr(self, "messages", None):
                # The transcript was rebuilt in place. Frozen prompt-cut copies
                # (keyed by id(message)) no longer describe these objects, and
                # the index-based continuous-memory cursor points at the wrong
                # messages. Drop the cut state and re-align the journal.
                self._prompt_cut_state = {}
                self._last_prompt_cut = None
                self._realign_memory_journal(previous, target)
        return changed

    def _realign_memory_journal(self, previous, target):
        """Append only the messages a transcript repair actually introduced.

        The repair keeps surviving message objects but drops orphan tool
        results, normalises assistant ``tool_calls`` and inserts synthetic tool
        messages, so indices shift.  Re-walking from the continuous-memory
        cursor would append already-logged messages a second time; instead
        append only the messages that were not in the journal before the
        rebuild, then baseline the cursor at the rebuilt transcript.
        """
        cursor = max(int(getattr(self, "_memory_cursor", 0) or 0), 0)
        logged_before = {id(message) for message in previous[:cursor]}
        self._memory_cursor = len(target)
        if self._memory_active():
            log = self._memory_ensure()
            if log is not None:
                for index, message in enumerate(target):
                    if (not isinstance(message, dict)
                            or id(message) in logged_before):
                        continue
                    try:
                        log.append(message, segment=self.history_index,
                                   message_index=index)
                    except Exception as exc:  # noqa: BLE001 - never break loop
                        self.console.note(
                            f"Could not append to continuous memory: {exc}",
                            "warn")
                        self._memory_cursor = index
                        return

    def _run_tool_calls(self, tool_calls):
        self.console.note(f"LLM is trying to call {len(tool_calls)} tool(s).", "info")
        # Show a "… calling tool" spinner (in-place, non-scrolling) while the
        # tool(s) execute, mirroring the thinking spinner that covers the LLM
        # call. Always stopped (finally) so it can never leak into the next turn.

        try:
            for index, call in enumerate(tool_calls):
                function = (call or {}).get("function") or {}
                name = function.get("name", "?")
                try:
                    params = json.loads(function.get("arguments") or "{}")
                except (json.JSONDecodeError, TypeError):
                    params = {}
                if not isinstance(params, dict):
                    params = {}
                call_id = (call or {}).get("id") or f"call-{index}"
                started = time.monotonic()
                self._log_tool_call(call_id, name, params)
                hook = getattr(self.console, "tool_call_started", None)
                if hook is not None:
                    hook(call_id, name, params)
                self._begin_activity(f"running tool {name}")
                self._last_tool_result_text = ""
                completed = False
                try:
                    self._run_one_tool_call(call)
                    completed = True
                finally:
                    self._end_activity()
                    finished = getattr(self.console, "tool_call_finished", None)
                    result = self._last_tool_result_text
                    if not completed:
                        result = "Error: cancelled by user."
                    if finished is not None:
                        finished(call_id, name, params, result,
                                 completed=completed,
                                 duration=time.monotonic() - started)
                    self._log_tool_result(
                        call_id, name, params, result,
                        (time.monotonic() - started) * 1000.0)
                if completed:
                    self._note_tool_outcome(name, params,
                                            self._last_tool_result_text)
        finally:
            self.console.stop_tool_call()
        self._inject_runtime_recovery()

    def _run_one_tool_call(self, call):

        call = call or {}
        # ``or {}`` (not merely a default) because a malformed server response can
        # carry an explicit ``"function": null``; indexing through that used to
        # raise AttributeError and kill the whole session instead of reporting a
        # bad tool call back to the model.
        function = call.get("function") or {}
        call_id = call.get("id", "")
        name = function.get("name", "") or ""
        params_str = function.get("arguments", "{}")
        self.console.start_tool_call(tool_name=name)

        try:
            tool_params = json.loads(params_str)
        except (json.JSONDecodeError, TypeError):
            self.console.note(f"Error parsing arguments for tool {name}", "error")
            self._append_tool_result(call_id,
                f"Error: the arguments for tool {name} were not valid JSON "
                f"({params_str!r}). Pass a JSON object of named parameters.")
            return

        # The arguments must be a JSON object (a model occasionally emits a bare
        # list/string). Treat that as a normal tool error rather than crashing on
        # ``tool_params.get(...)`` below.
        if not isinstance(tool_params, dict):
            self.console.note(f"Tool {name} was called with non-object arguments.", "error")
            self._append_tool_result(call_id,
                f"Error: the arguments for tool {name} must be a JSON object of "
                f"named parameters, got {type(tool_params).__name__}.")
            return

        # Sub-agent: delegate the task to a sub-agent (which spins up its own
        # nested AgentSession) and feed the result back as the tool result.
        if name in self.subagents_registry:
            result = self._run_subagent(name, tool_params)
            self._append_tool_result(call_id, result)
            return

        if name not in self.tools_dict:
            self.console.note(f"Unknown tool: {name}, params {params_str}", "error")
            self._append_tool_result(call_id,
                f"Error: Unknown tool: {name}, params {params_str}")
            return

        # 1) Sandbox: keep every filesystem tool inside --allowed-dir. (In plan
        #    mode the tracking files are maintained by the loop directly -- not
        #    through agent tools -- so nothing here needs an exemption.)
        if (not getattr(self, "full_file_access", False)
                and not tool_paths_are_allowed(name, tool_params, self.allowed_dir)
                and not self._is_report_file(name, tool_params)):
            # The one exemption is a sub-agent's own report.md, which lives under
            # the cache dir (outside --allowed-dir) so the parent can read it.
            self.console.note(
                f"File operation not allowed outside allowed directory: {self.allowed_dir}", "error")
            self._append_tool_result(call_id,
                f"Error: File operation not allowed outside allowed directory: {self.allowed_dir}")
            return

        # 1b) read_file on a raster image: text tools cannot represent it, so
        # attach the image as a user content block after the tool result.
        if name == "read_file":
            image_path = tool_params.get("file_path")
            if media.is_image_path(image_path):
                try:
                    text, ref = self._attach_image_from_read(image_path)
                except (OSError, ValueError) as exc:
                    self._append_tool_result(
                        call_id, f"Error: could not read image {image_path}: {exc}")
                    return
                self._append_tool_result(call_id, text)
                self._append_message({
                    "role": "user",
                    "content": media.user_content(
                        f"Image read from the task: {image_path}", [ref]),
                }, "image_note")
                return

        # 2) Shell-safety classifier (DENY / ASK / ALLOW), always enforced.
        background_action = (str(tool_params.get("action", "")).lower()
                             if name == "background" else "")
        background_kind = (str(tool_params.get("kind", background_mod.SHELL)).lower()
                           if name == "background" else background_mod.SHELL)
        background_shell = (name == "background"
                            and background_action == "start"
                            and background_kind == background_mod.SHELL)
        background_subagent = (name == "background"
                               and background_action == "start"
                               and background_kind == background_mod.SUBAGENT)
        if background_subagent and not self.enable_subagents:
            self.console.note("Background sub-agent requested but sub-agents are disabled.", "error")
            self._append_tool_result(call_id,
                "Error: sub-agents are not enabled in this session.")
            return
        if background_shell and not shell_execution_enabled(self.args):
            self.console.note("Background shell requested but shell execution is disabled.", "error")
            self._append_tool_result(call_id,
                "Error: shell execution is disabled in this session.")
            return

        shell_cmd = None
        if name == "run_shell_command":
            shell_cmd = str(tool_params.get("command", ""))
            tier, reason = shell_safety_utils.classify_command(shell_cmd)
            if shell_safety_utils.is_deny(tier):
                self.console.note(f"Refusing to run dangerous command: {shell_cmd!r} ({reason})", "error")
                self._append_tool_result(call_id,
                    f"Command refused for safety reasons ({reason}): {shell_cmd!r}. Please choose a safer command.")
                return
        elif background_shell:
            shell_cmd = str(tool_params.get("command", ""))
            tier, reason = shell_safety_utils.classify_command(shell_cmd)
            if shell_safety_utils.is_deny(tier):
                self.console.note(f"Refusing to run dangerous command: {shell_cmd!r} ({reason})", "error")
                self._append_tool_result(call_id,
                    f"Command refused for safety reasons ({reason}): {shell_cmd!r}. Please choose a safer command.")
                return
        else:
            tier = reason = None

        # 3) Permission prompt. Either the user asked for prompts on every call,
        #    the shell-safety classifier flagged this command as risky (ASK), or
        #    an external tool provider declared that it requires approval.
        entry = self.tools_dict.get(name) or {}
        needs_approval = bool(entry.get("requires_permission")) and not sudo_disables_prompts(self.args)
        always_allowed = name in getattr(self, "session_allowed_tools", set())
        if (not always_allowed
                and (needs_permission(self.args, shell_cmd, tier) or needs_approval)):
            if self.background_mode:
                # A sub-agent has no human to ask (and forwarding the prompt to
                # the parent would hang an unattended parent). Refuse instead of
                # running: background mode never widens what the session may do.
                self.console.note(
                    f"Background session: refusing {name} (would need permission).", "warn")
                self._append_tool_result(call_id,
                    f"Refused: tool {name} requires user confirmation, which is not "
                    f"available in this unattended (background) session. Use a "
                    f"non-interactive alternative.")
                return
            ok = self._ask_permission(name, params_str, shell_cmd, tier, reason)
            if not ok:
                self._append_tool_result(call_id,
                    f"User denied permission for tool {name} and params {params_str}.")
                return

        # 4) Execute the tool. In non-verbose mode the tool call (and the usage
        #    line above) lives in the transient region: it flashes while the
        #    agent works and is cleared in place, keeping the transcript down to
        #    just the turns. In verbose mode everything is printed permanently.
        transient = not self.console.verbose
        func = self.tools_dict[name]["function"]
        call_params = dict(tool_params)
        if name == "run_shell_command" and "timeout" not in call_params:
            call_params["timeout"] = self.args.tool_timeout
        while True:
            result = call_function_with_timeout(
                func, call_params, name,
                timeout_seconds=self.args.tool_timeout,
                console=self.console)
            if not self._offer_timeout_increase(name, result):
                break
            call_params = dict(call_params)
            call_params["timeout"] = self.args.tool_timeout

        self.console.tool_call_display(name, tool_params, result, transient=transient)
        self._append_tool_result(call_id, str(result))

    def _run_background_subagent(self, name, task, max_steps, should_stop):
        """Worker for a background sub-agent task (called from its thread)."""
        subagent = self.subagents_registry.get(name)
        if subagent is None:
            return f"Error: unknown sub-agent {name!r}."
        try:
            return subagent.run(task, parent=self, max_steps=max_steps,
                                should_stop=should_stop)
        except Exception as e:  # noqa: BLE001 - reported as the task result
            return f"Error: sub-agent {name!r} failed: {e}"

    def _run_subagent(self, name, tool_params):
        """Run a sub-agent for ``task`` and return the text to feed back."""
        subagent = self.subagents_registry[name]
        task = tool_params.get("task", "")
        # Models routinely send integers as strings; coerce once, here, so the
        # child's step cap is a number (``"5"`` used to raise a TypeError inside
        # the nested loop, failing the delegation).
        max_steps = _safe_int(tool_params.get("max_steps"), 0) or None
        # Everything the model passed beyond the two common knobs is a
        # per-invocation option for the sub-agent (e.g. ``sources``). Forward it
        # instead of silently dropping it.
        extra = {key: value for key, value in tool_params.items()
                 if key not in ("task", "max_steps")}
        self.console.note(f"Delegating to sub-agent '{name}' (task: {oneline(task, 80)})", "info")
        try:
            result = subagent.run(task, parent=self, max_steps=max_steps, **extra)
            self.console.note(f"Sub-agent '{name}' finished.", "ok")
            return result
        except Exception as e:
            self.console.note(f"Sub-agent '{name}' failed: {e}", "error")
            return f"Error: sub-agent '{name}' failed: {e}"

    def _offer_timeout_increase(self, name, result):
        """Offer a larger shell timeout after a timed-out shell command."""
        if getattr(self, "background_mode", False):
            return False
        if name != "run_shell_command":
            return False
        text = str(result or "").strip().lower()
        if not (text.startswith("error:") and "timed out" in text):
            return False
        current = int(getattr(self.args, "tool_timeout",
                              DEFAULT_TOOL_TIMEOUT) or 0)
        next_limit = next_tool_timeout(current)
        if next_limit is None or next_limit > TOOL_TIMEOUT_MAX:
            return False
        options = [
            f"Increase timeout to {next_limit}s and retry",
            f"Keep the {current}s timeout",
        ]
        title = (
            f"Shell command timed out after {current}s. "
            f"Increase the shell timeout to {next_limit}s and retry?")
        choice = self.console.choose(title, options, default=2)
        if choice != 1:
            return False
        self._apply_settings({"tool-timeout": str(next_limit)},
                             confirm_cache=False, announce=False)
        self.console.note(
            f"Shell timeout increased to {next_limit}s; retrying command.",
            "ok")
        return True

    def _ask_permission(self, name, params_str, shell_cmd, tier, reason):
        """Prompt the user to confirm a tool call (ask-permission mode).

        Delegates the actual prompting -- a styled box plus the answer input --
        to the console so all interactive input lives in one place. Returns True
        to proceed."""
        try:
            granted = self.console.ask_permission(
                name, params_str, shell_cmd, tier, reason)
            self._log_permission(name, params_str, shell_cmd, tier, reason,
                                 granted)
            return granted
        except (EOFError, KeyboardInterrupt):
            self.console.note("Thank you. Goodbye! Saving history...", "info")
            self.shutdown()
            raise _Abort

    def _append_tool_result(self, call_id, content):
        self._last_tool_result_text = str(content)
        self._append_message(
            {"role": "tool", "tool_call_id": call_id, "content": str(content)},
            "tool", tool_call_id=call_id)

    def _print_assistant(self, text, reasoning=None):
        # A delimiter line before every agent turn keeps consecutive turns
        # visually separated (the assistant may reply several times in a row
        # in auto-mode, or right after a tool-call summary).
        self.console.divider()
        # The context-occupancy bar rides on the header, so "how full is the
        # window" is visible exactly when the user is reading a reply -- and it
        # refreshes every turn because it is recomputed from the projection
        # (which is reset after a compaction, so the bar drops back down there).
        self.console.turn("Assistant", text, accent="green",
                          badge=self._context_badge(), reasoning=reasoning)

    def _persist(self):
        """Write the current segment, recorder and usage totals to disk.

        Each write is attempted independently and none of them may raise: a full
        disk, a read-only cache dir or a permission hiccup has to degrade to a
        warning. Quitting must never crash, and a failed transcript save must not
        stop the usage totals (or the other way round) from being written.
        """
        def attempt(label, write):
            try:
                return write()
            except Exception as e:
                self.console.note(f"Could not save the {label}: {e}", "error")
                return None

        self._repair_dangling_tool_calls()
        self._memory_sync()
        attempt("history segment", lambda: save_history(
            self.messages, self.cache_dir, self.unique_id, self.history_index))
        attempt("history recorder", lambda: save_summary(
            self.summary, self.cache_dir, self.unique_id))
        usage_path = attempt("segment usage", lambda: save_usage_segment(
            self.token_stats, self.cache_dir, self.unique_id, self.history_index))
        total_path = attempt("session usage", lambda: save_total_usage(
            self.total_usage, self.cache_dir, self.unique_id))
        attempt("session metadata", lambda: write_session_info(self))
        if usage_path or total_path:
            self.console.note(
                f"Saved usage to: {usage_path} (session total: {total_path})", "info")

    def shutdown(self, farewell=True):
        """Persist and print a final summary (called on quit / exit).

        ``farewell=False`` is used by the fatal-exception path in :meth:`run`,
        which has already told the user (in red) that the session is being torn
        down: a cheerful "thanks and here is your state" box on top of a crash is
        the wrong note, and the state it would recap is the state that just
        failed. A user cancellation is different -- it is a normal end -- so the
        interrupt path still prints the farewell box.
        """
        if self.tui_active:
            self.console.stop_tui()
        background_cancelled = len(self.background_tasks.running())
        self.background_tasks.shutdown()
        self._exit_background = max(
            getattr(self, "_exit_background", 0), background_cancelled)
        if not getattr(self, "_session_started", False):
            # The user exited before a session was created (e.g. during the
            # resume/settings questions). There is nothing to persist, but the
            # good-bye box must still be shown.
            if farewell:
                self._farewell_no_session()
            return
        self._persist()
        segments = history_segment_indices(self.session_dir)
        # List what is really on disk. The old message claimed
        # "history_0..{history_index}.json", which was a lie after a /reset had
        # removed the higher segments (or moved the session back onto an earlier
        # one) -- it named files that no longer existed and hid the ones that did.
        if segments:
            present = (f"history_{segments[0]}.json"
                       if len(segments) == 1 else
                       f"history_{segments[0]}..{segments[-1]}.json")
        else:
            present = f"history_{self.history_index}.json"
        self.console.note(
            f"Saved session to {self.cache_dir}/{self.unique_id}/ "
            f"({present} + summary_history.json).", "ok")
        # The detailed per-field usage block is verbose-only (the console
        # documents it that way); in the quiet default view the good-bye box
        # below carries the same totals, so nothing is lost by leaving it out.
        if self.event_log is not None and self._event_log_ready:
            try:
                self.event_log.emit(
                    "session_end", history_index=self.history_index,
                    segment_count=len(segments),
                    total_usage=dict(self.total_usage))
            except Exception:
                pass
        if self.console.verbose:
            self.console.usage_summary(self.total_usage)
        if farewell:
            self._farewell(segments)

    def _farewell_no_session(self):
        """Print a good-bye box when the user exits before a session starts."""
        if self._farewell_shown:
            return
        self._farewell_shown = True
        print_no_session_farewell(self.console, self.model, self.started_at)

    def _farewell(self, segments=None):
        """Print the good-bye box: version, sign-off and what the session left.

        Printed once (see ``_farewell_shown``) and only on a normal exit. It
        restates the state in one glanceable place -- the same facts the user
        would otherwise have to piece together from the save note, ``/history``
        and the (verbose-only) usage readout, which in the quiet default view
        means they saw none of it.
        """
        if self._farewell_shown:
            return
        self._farewell_shown = True
        from . import __version__ as version

        if segments is None:
            segments = history_segment_indices(self.session_dir)
        if not segments:
            where = f"history_{self.history_index}.json"
        elif len(segments) == 1:
            where = f"history_{segments[0]}.json"
        else:
            where = f"history_{segments[0]}..{segments[-1]}.json"

        turns = len(self.summary)
        usage = self.total_usage or {}

        elapsed = max(time.monotonic() - getattr(self, "started_at",
                                                  time.monotonic()), 0.0)
        hours, remainder = divmod(int(elapsed), 3600)
        minutes, seconds = divmod(remainder, 60)
        duration = (f"{hours}h {minutes:02d}m" if hours
                    else f"{minutes}m {seconds:02d}s")
        cancelled = getattr(self, "_exit_background", 0)
        rows = [
            ("session id", self.unique_id),
            ("model", self.model or "(auto)"),
            ("saved under", f"{self.cache_dir}/{self.unique_id}/"),
            ("history", f"{where} (segment {self.history_index}), "
                        f"{plural(len(self.messages), 'message')}"),
            ("conversation", plural(turns, "recorded turn")),
            ("duration", duration),
            ("tokens", f"{usage_int(usage, 'prompt_tokens'):,} in / "
                       f"{usage_int(usage, 'completion_tokens'):,} out "
                       f"({usage_int(usage, 'total_tokens'):,} total)"),
            ("calls", f"{usage_int(usage, 'llm_calls'):,} LLM, "
                      f"{usage_int(usage, 'tool_calls'):,} tool"),
            ("background", (f"{plural(cancelled, 'task')} cancelled on exit"
                            if cancelled else "none running")),
            ("resume", "mini-code --load-last-session"),
        ]
        self.console.farewell(version, rows)

    # -- single LLM turn ---------------------------------------------------

    def _rollover_history(self, force=False):
        """Compact the history if the budget says so (or always, with ``force``).

        ``force`` is what ``/compact`` uses: the same rollover, the same
        bookkeeping, just without waiting for the token budget to trip.
        Returns True when a rollover happened.
        """
        segment_before = dict(self.token_stats)
        # Flush newly appended messages (user input, loop injections, the
        # in-flight tool exchange) to continuous memory before any rollover
        # replaces the transcript.
        self._memory_sync()
        # The segment as it stands *before* compaction: it has to be flushed to
        # disk as it is being closed (see below), because nothing else writes it.
        closing_messages = self.messages
        projected = self._projected_input_tokens()
        token_limit = 1 if force else self.compaction_budget.token_limit
        self.messages, did_compact, new_index = maybe_compact(
            self.messages, self.server_url, self.model, self.api_key,
            self.args.llm_timeout, self.token_stats, self.history_index,
            token_limit=token_limit,
            reserved_output_tokens=self.compaction_budget.reserved_output_tokens,
            current_tokens=None if force else projected,
            plan_hook=self._handle_compaction if self.plan_mode else None,
            console=self.console,
            preserve=self._persistent_messages,
            strategy=self.compaction_strategy,
            prediction_hook=self._compaction_prediction_hook,
            event_log=self.event_log if self._event_log_ready else None,
        )
        # The compaction call itself was billed to the segment that is being
        # closed, so fold its delta into the session total here (the rollover
        # below zeroes the segment counters).
        self._bill_compaction(segment_before)

        if did_compact:
            # The transcript was replaced; cached clipping decisions no longer
            # describe these message objects.
            self._prompt_cut_state = {}
            self._last_prompt_cut = None
            # The paged rollover reuses system/preamble/tail messages that are
            # already logged and adds a synthetic checkpoint; baseline the
            # cursor at the rebuilt transcript so only future appends are logged.
            self._memory_cursor = len(self.messages)
            # The transcript was replaced, so the last prompt-size report now
            # describes a conversation that no longer exists. Dropping it makes
            # the next projection a plain estimate of the (much shorter)
            # compacted history rather than a stale, over-large number that
            # would trigger compaction again immediately.
            self.last_prompt_tokens = 0
            self.last_prompt_message_count = 0
            # Close the old segment's files before moving on: its spend is
            # preserved for the totals, and its *messages* are flushed so the
            # recorder keeps pointing at a transcript that really exists on disk.
            # Nothing else writes a closing segment -- the interactive loop only
            # persists on quit -- so without this history_{n}.json would be short
            # by every turn recorded in that segment, and /reset (or a restore)
            # would rewind to a state the user never saw.
            try:
                save_usage_segment(self.token_stats, self.cache_dir, self.unique_id,
                                   self.history_index)
                save_history(closing_messages, self.cache_dir, self.unique_id,
                             self.history_index)
            except Exception as e:
                self.console.note(
                    f"Could not save the closed history segment "
                    f"history_{self.history_index}.json: {e}. The compacted "
                    f"conversation is unaffected, but /reset back into that "
                    f"segment may be incomplete.", "warn")
            self.history_index = new_index
            self.token_stats = empty_usage()
            # Snapshot the compacted messages into the new segment so its turns
            # are preserved, and record the summary as the first turn of it.
            save_history(self.messages, self.cache_dir, self.unique_id, self.history_index)
            if self.compaction_strategy == compaction_mod.CONTINUOUS_MEMORY:
                self._record_turn(
                    f"checkpoint: history_{new_index - 1}.json "
                    f"({plural(len(closing_messages), 'message')}) paged to "
                    f"continuous memory; history_{self.history_index}.json "
                    f"started",
                    self.messages)
            else:
                self._record_turn(
                    f"summary: history_{new_index - 1}.json "
                    f"({plural(len(closing_messages), 'message')}) compacted into a "
                    f"summary; history_{self.history_index}.json started",
                    self.messages)

        return did_compact

    def _step(self, keep_final_response=True):
        """Run a single LLM turn: call the model, render its text, run its tool
        calls. Returns True if the LLM made tool calls and we're in auto-mode,
        signalling the loop to continue without asking the user.

        ``keep_final_response=False`` is the ``plan-verify`` strategy's final
        check: a step that makes no tool calls is still shown to the user, but
        is not appended to the transcript (and not recorded). A step that does
        call tools is kept normally.
        """
        # Ensure no interrupted tool call can reach the model server.
        if self._repair_dangling_tool_calls():
            self.console.note(
                "Repaired an interrupted tool call in history.", "warn")
        # Safe boundary: a protocol client may pause the turn here so it can
        # apply settings changes before the next model call.
        self.console.pause_point()
        # Keep long sessions within the model's context window. Compaction
        # rolls the session over to a fresh history segment (history_index + 1)
        # and returns that bump so the recorder can stay flat across it.
        self._rollover_history()

        # Show a "… thinking" spinner while the LLM works (in-place, non-scrolling;
        # a no-op on non-TTY / ASCII output). Stopped right after the call returns.
        # Capture the transcript length *before* the call: this is exactly how
        # many messages the reported prompt_tokens describe. The request copy
        # may have old tool outputs clipped (self.messages is never mutated).
        sent_message_count = len(self.messages)
        request_messages = self.messages
        cut_budget = self._prompt_cut_budget()
        cut_stats = None
        if cut_budget > 0:
            cut_mode = getattr(self.args, "prompt_cut_mode",
                               prompt_cut.DEFAULT_CUT_MODE)
            stable = cut_mode != "sliding"
            request_messages = prompt_cut.cut_messages_for_request(
                self.messages, max_tokens=cut_budget,
                keep_recent_tool_messages=getattr(
                    self.args, "prompt_cut_keep_tool_messages",
                    prompt_cut.DEFAULT_KEEP_TOOL_MESSAGES),
                old_tool_chars=getattr(
                    self.args, "prompt_cut_old_tool_chars",
                    prompt_cut.DEFAULT_OLD_TOOL_CHARS),
                recent_tool_chars=getattr(
                    self.args, "prompt_cut_recent_tool_chars",
                    prompt_cut.DEFAULT_RECENT_TOOL_CHARS),
                stable=stable,
                state=self._prompt_cut_state if stable else None)
            cut_stats = self._prompt_cut_stats(
                cut_budget, cut_mode, request_messages)
        self._last_prompt_cut = cut_stats
        self.console.start_thinking()
        self._begin_activity(
            f"waiting for LLM response ({self.model or 'model'})")
        try:
            response_text, tool_calls, usage, reasoning_content = \
                utils.unpack_llm_result(
                    self._call_llm(
                        "main",
                        request_messages,
                        max_tokens=self.args.max_tokens,
                        temperature=self.args.temperature,
                        model=self.model,
                        server_url=self.server_url,
                        tools=self.llm_tools,
                        api_key=self.api_key,
                        timeout=self.args.llm_timeout,
                        console=self.console,
                        stream_callback=getattr(
                            self.console, "stream_delta", None),
                        cancel_check=getattr(
                            self.console, "is_cancelled", None),
                        event_extra=({"prompt_cut": cut_stats}
                                     if cut_stats else None),
                    ))
        finally:
            self.console.stop_thinking()
            self._end_activity()

        # A failed LLM call returns (None, None, None, None): treat it as "nothing
        # happened this step" so the loop degrades gracefully (records a note
        # and re-prompts) instead of crashing.
        if usage is None:
            response_text = response_text or ""
            usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "tool_calls": self.total_usage["tool_calls"],
            }

        self._record_usage(usage)
        if cut_budget > 0:
            # The server reported the token count of the *clipped* request;
            # using it for the persisted transcript would make compaction and
            # the context bar undercount the full history. Keep the projection
            # on the full-transcript heuristic while prompt cutting is active.
            self.last_prompt_tokens = 0
            self.last_prompt_message_count = 0
        else:
            self._note_prompt_size(usage, sent_message_count)
        made_tool_calls = bool(tool_calls)
        if made_tool_calls:
            self.token_stats["tool_calls"] += len(tool_calls)
            self.total_usage["tool_calls"] += len(tool_calls)
            # The model predicted more tool calls: once the work settles down a
            # completion review is due again.

        if response_text:
            self._print_assistant(response_text, reasoning_content)
        elif reasoning_content:
            self.console.assistant_reasoning(reasoning_content)

        # Append the assistant turn exactly as the server returned it. The
        # thinking-mode ``reasoning_content`` belongs on this message and must
        # be sent back verbatim on every later request that carries ``tools``:
        # DeepSeek V3.2+ rejects the follow-up with HTTP 400
        # ("The `reasoning_content` in the thinking mode must be passed back to
        # the API") when an earlier assistant turn dropped it. It is stored but
        # never rendered -- it is the model's private scratchpad, not the reply,
        # so ``_print_assistant`` is still fed only ``response_text``.
        # The field is added *only* when the server actually returned it (an
        # empty string counts: that is what such a model returns when it did no
        # reasoning), so non-thinking models and older transcripts keep exactly
        # the message shape they had before.
        assistant_message = {"role": "assistant", "content": response_text}
        if tool_calls:
            assistant_message["tool_calls"] = tool_calls
        if reasoning_content is not None:
            assistant_message["reasoning_content"] = reasoning_content
        dropped_final = not keep_final_response and not tool_calls
        self.messages.append(_stamp_message(assistant_message))
        if not dropped_final:
            self._log_message_at(
                len(self.messages) - 1, assistant_message, "assistant",
                request_id=getattr(self, "_last_llm_request_id", None))

        if tool_calls:
            self._run_tool_calls(tool_calls)
        elif dropped_final:
            # plan-verify: the final no-tool answer is a verification check, not
            # a transcript turn. It has already been printed for the user; do
            # not store it (or record it) as part of the conversation.
            self.messages.pop()

        truncated = (usage or {}).get("finish_reason") == "length"
        if response_text or made_tool_calls:
            # The nudge budget is for a *consecutive* run of empty/truncated
            # replies. A successful step means the model recovered; a later
            # truncation gets a fresh set of retries instead of inheriting a
            # budget exhausted earlier in a long session.
            self._truncated_retries = 0
        if not response_text and not made_tool_calls:
            if truncated and self._truncated_retries < TRUNCATED_RETRY_LIMIT:
                # A thinking model can spend the whole output budget on reasoning
                # and return neither text nor a tool call. Ending the session
                # there throws away a whole benchmark trial (the patch comes back
                # empty and the instance is scored unresolved), so nudge it --
                # bounded, so a model that only ever rambles still stops. Later
                # attempts are more explicit about the need to be concise.
                self._truncated_retries += 1
                self.console.note(
                    "The reply hit the output-token limit before any answer or "
                    "tool call; asking it to continue.", "warn")
                nudge = TRUNCATED_RETRY_NUDGES[
                    min(self._truncated_retries - 1,
                        len(TRUNCATED_RETRY_NUDGES) - 1)]
                self._append_message(
                    {"role": "user", "content": nudge}, "nudge")
                self._memory_sync()
                return True
            self.console.note("Warning: no response was given by the LLM.", "error")

        # Record the assistant reply and its tool results/loop injections in
        # the append-only continuous-memory log.
        self._memory_sync()
        # Mirror the running tool-call total into this call's usage dict so the
        # per-call usage line reports the actual tool-call count (the server
        # does not, so usage.get("tool_calls") would always be 0 otherwise).
        usage["tool_calls"] = self.total_usage["tool_calls"]
        # Print the usage line LAST, transiently in the quiet default view (it
        # is cleared in place by the next step, so it always sits at the very
        # bottom of the screen instead of making the transcript scroll) and
        # permanently under --verbose. Passing ``transient=None`` is exactly
        # that policy; forcing ``False`` made every step's line permanent even
        # in non-verbose mode.
        self.console.usage_line(usage, transient=None,
                                llm_calls=self.total_usage["llm_calls"])

        # Append this step's turn to the high-level recorder. On compaction the
        # recorder was already seeded for the new segment above, so this becomes
        # that segment's next turn (assistant / tool call), pointing at the
        # freshly appended message -- the end-of-turn snapshot /reset targets.
        if dropped_final:
            # The response was deliberately not appended; there is no message
            # for a recorder turn to point at.
            pass
        elif tool_calls:
            self._record_turn(
                f"tool call(s): {', '.join(tc.get('function', {}).get('name', '?') for tc in tool_calls)}",
                self.messages)
        elif response_text:
            self._record_turn("assistant", self.messages)
        else:
            # A step that produced neither text nor tool calls (a failed call, or
            # a model that answered with nothing) still appended an assistant
            # message, so it is recorded as well. The recorder must cover the
            # *final* message: otherwise a bare /reset sees an unrecorded tail
            # and refuses to touch a conversation that is in fact settled.
            self._record_turn("assistant (no response)", self.messages)

        return made_tool_calls and self.args.auto_mode


class _Abort(Exception):
    """Raised to unwind the permission prompt after a Ctrl-C / shutdown."""


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    if getattr(args, "list_providers", False):
        from . import providers
        print(json.dumps(providers.state(args.providers_file), indent=2,
                         ensure_ascii=False))
        return 0
    if getattr(args, "provider", None):
        from . import providers
        try:
            selected = providers.resolve_provider(
                args.provider, args.providers_file)
        except providers.ProviderError as exc:
            sys.stderr.write(f"mini-code: provider error: {exc}\n")
            return 2
        if selected.get("base_url") and args.url == DEFAULT_MODEL_URL:
            args.url = selected["base_url"]
        if selected.get("model") and not getattr(args, "model", None):
            args.model = selected["model"]
        if selected.get("api_key") and not getattr(args, "api_key", None):
            args.api_key = selected["api_key"]
    if getattr(args, "export_training", None):
        if not args.export_out:
            sys.stderr.write(
                "mini-code: --export-out PATH is required with "
                "--export-training (use '-' for stdout)\n")
            return 2
        from . import training
        try:
            summary = training.export_session(
                args.export_training, args.export_out,
                cache_dir=args.cache_dir, mode=args.export_mode,
                include_aux=args.export_include_aux,
                include_failed=args.export_include_failed,
                exclude_compacted=args.export_exclude_compacted,
                materialize_images=args.export_materialize_images)
        except Exception as exc:
            sys.stderr.write(f"mini-code: export failed: {exc}\n")
            return 1
        if args.export_out != "-":
            print(f"Exported {summary['examples']} {summary['mode']} example(s) "
                  f"to {summary['output']}")
        else:
            sys.stderr.write(
                f"Exported {summary['examples']} {summary['mode']} example(s)\n")
        return 0
    if getattr(args, "list_sessions", False):
        from . import protocol
        return protocol.run_list_sessions(args)
    if getattr(args, "protocol", False):
        from . import protocol
        return protocol.run_protocol(args)
    # Startup deliberately does not load previous-session settings: the resume
    # offer comes first, then the chosen session imports its own settings.
    session = AgentSession(args, defer_model=True)
    session.run(initial_prompt=args.prompt)


if __name__ == "__main__":
    main()
