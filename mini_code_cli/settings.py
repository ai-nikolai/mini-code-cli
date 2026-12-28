"""Session-local settings: load, merge, validate and persist.

A session owns one small JSON file next to its history::

    <cache-dir>/<session-id>/settings.json

There is deliberately no global profile.  A bare ``mini-code`` imports the
settings of the most recent session (the existing ``.mini/last_session.json``
pointer), re-checks the saved model/key, and asks the provider/model questions
before a new session.  The file is mode 0600 because it may contain API keys
for one or more endpoint/model pairs.

Precedence is: explicit CLI arguments, environment, the previous session's
settings, then built-in defaults.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any

from . import compaction as compaction_mod
from . import planning
from . import prompt_cut
from . import recovery
from . import ui
from . import utils
from .config import (
    DEFAULT_HTTP_TIMEOUT,
    DEFAULT_MODEL_URL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOOL_TIMEOUT,
)
from .persistence import find_last_session_dir, resolve_session_dir

SETTINGS_FILENAME = "settings.json"
#: Bump when the on-disk layout changes. Only this layout is written and read:
#: ``{"version", "values", "api_keys", "api_key_envs"}`` with the keys scoped
#: by ``url|model``. Older top-level ``api_key``/``api_key_env`` fields are not
#: migrated or read.
SETTINGS_VERSION = 2

#: Model/key validation is a best-effort startup probe; keep it short so an
#: unreachable server does not delay an interactive session for long.
MODEL_CHECK_TIMEOUT = 5

#: ``source_dir`` sentinel: resolve the source from --restore-session or the
#: last-session pointer, preserving the older resolve_for_startup behavior.
_AUTO_SOURCE = object()


def key_id(url, model):
    """Stable id for a key scoped to one endpoint + model pair."""
    return f"{str(url or '').rstrip('/')}|{model or ''}"


@dataclass(frozen=True)
class SettingSpec:
    """One user-editable setting.

    ``cache`` is shown by ``/settings`` and decides whether applying the value
    invalidates the LLM prompt cache: ``none``, ``prompt``, ``tools``, or
    ``model``.  A setting that affects tools also affects the generated prompt.
    """

    name: str                         # CLI-ish name used by /settings
    attr: str                         # argparse dest
    kind: str                         # str | int | float | bool | choice
    default: Any
    choices: tuple[str, ...] = ()
    mutable: bool = True
    cache: str = "none"
    label: str = ""
    help: str = ""
    choice_help: dict[str, str] = field(default_factory=dict)


#: Display groups, in table order. Every mutable setting appears exactly once.
SETTINGS_GROUPS = (
    ("Model & connection", ("model", "url", "api_key")),
    ("Generation", ("temperature", "max_tokens", "max_context_tokens")),
    ("Planning", ("plan", "plan_strategy", "strict_verify", "allow_nudge",
                  "nudge_limit", "verify_context_tokens", "grounded_verify")),
    ("Compaction", ("compaction_strategy",)),
    ("Prompt budget", ("prompt_cut_tokens", "prompt_cut_mode",
                       "prompt_cut_old_tool_chars",
                       "prompt_cut_recent_tool_chars",
                       "prompt_cut_keep_tool_messages")),
    ("Tools & permissions",
     ("enable_shell", "full_file_access", "enable_subagents", "enable_skills",
      "sudo", "ask_permission", "background")),
    ("Runtime limits", ("tool_timeout", "llm_timeout")),
    ("Agent behaviour", ("runtime_strategy", "dynamic_todo_tracking",
                         "auto_mode", "scratchpad")),
    ("Display", ("display_mode",)),
)

GROUP_BY_ATTR = {
    attr: title for title, attrs in SETTINGS_GROUPS for attr in attrs
}


def _specs():
    # The order follows SETTINGS_GROUPS; /settings numbers are 1-based in this
    # order. Labels/help/choice_help are the single source of truth shared by
    # the CLI, protocol clients and docs/SETTINGS.md.
    return (
        SettingSpec(
            "model", "model", "str", None, cache="model",
            label="Model",
            help="Model id served by the endpoint. Leave blank to let mini-code detect one."),
        SettingSpec(
            "url", "url", "str", DEFAULT_MODEL_URL, cache="model",
            label="Server URL",
            help="OpenAI-compatible chat-completions endpoint, e.g. http://localhost:30000 or https://api.deepseek.com."),
        SettingSpec(
            "api-key", "api_key", "str", "", mutable=True, cache="model",
            label="API key",
            help="Stored with this session by mini-code in settings.json (mode 0600). Prefer providers to manage keys."),
        SettingSpec(
            "temperature", "temperature", "float", DEFAULT_TEMPERATURE,
            label="Temperature",
            help="Sampling temperature for model replies (0 = deterministic)."),
        SettingSpec(
            "max-tokens", "max_tokens", "int", None,
            label="Max reply tokens",
            help="Maximum output tokens per reply. Blank derives the default from the model."),
        SettingSpec(
            "max-context-tokens", "max_context_tokens", "int", None,
            label="Compaction budget",
            help="Input-token budget before history is compacted. Blank derives it from the model context window minus reply reserve."),
        SettingSpec(
            "plan", "plan", "bool", False, cache="prompt",
            label="Plan mode",
            help="Keep CURRENT_GOAL.md and CURRENT_PLAN.md and run planning/verification steps."),
        SettingSpec(
            "plan-strategy", "plan_strategy", "choice",
            planning.DEFAULT_PLAN_STRATEGY,
            choices=planning.PLAN_STRATEGIES, cache="prompt",
            label="Plan strategy",
            help="How plan mode authors, reviews and verifies plans.",
            choice_help={
                "plan-verify2": "Author a plan, verify work with a machine-readable DONE/INCOMPLETE verdict, and skip the final step on DONE.",
                "plan-verify": "Author a plan, review it when work settles, and keep the final step only when it calls a tool.",
                "plan-verify-step": "Author a plan, review it, and always run one final step.",
                "open-plan": "The agent maintains its own plan document under the working directory; the loop does not author or review it.",
            }),
        SettingSpec(
            "strict-verify", "strict_verify", "bool", False,
            label="Strict verification",
            help="Use evidence-based verification prompts for planning/review stages; unproven requirements count as unfinished."),
        SettingSpec(
            "verify-context-tokens", "verify_context_tokens", "int", 0,
            cache="prompt",
            label="Verify context budget (tokens)",
            help="Token budget for the transcript rendered into plan/review/verify prompts. 0 keeps the full transcript."),
        SettingSpec(
            "grounded-verify", "grounded_verify", "bool", False,
            cache="prompt",
            label="Grounded verification",
            help="Give the completion verifier recent tool outputs and a read-only git status/diff snapshot as ground-truth evidence."),
        SettingSpec(
            "allow-nudge", "allow_nudge", "bool", False,
            label="Allow continuation nudge",
            help="In plan mode, ask text-only replies to continue (or answer DONE) before reviewing the plan."),
        SettingSpec(
            "nudge-limit", "nudge_limit", "int", 1,
            label="Nudge limit",
            help="Maximum continuation nudges per text-only stop."),
        SettingSpec(
            "compaction-strategy", "compaction_strategy", "choice",
            compaction_mod.DEFAULT_COMPACTION_STRATEGY,
            choices=compaction_mod.strategy_choices(), cache="tools",
            label="Compaction strategy",
            help="What survives when history is compacted at the context limit.",
            choice_help={
                "summarise": "Summary only (default): replace older turns with an LLM-written summary.",
                "predict-files": "Summary plus re-reading the files the model predicts it still needs.",
                "predict-messages": "Summary plus the original messages the model predicts are worth keeping.",
                "continuous_memory": "No summary: page old turns to an append-only log and retrieve them with memory_search/memory_read/memory_tail.",
            }),
        SettingSpec(
            "prompt-cut-tokens", "prompt_cut_tokens", "int", 0, cache="prompt",
            label="Prompt cut budget (tokens)",
            help="Estimated-token budget for each main request; large tool outputs and messages are clipped in the request copy only. 0 disables prompt cutting."),
        SettingSpec(
            "prompt-cut-mode", "prompt_cut_mode", "choice",
            prompt_cut.DEFAULT_CUT_MODE, choices=prompt_cut.CUT_MODES,
            cache="prompt",
            label="Prompt cut mode",
            help="How clipped tool outputs are decided across requests.",
            choice_help={
                "stable": "Clip each message once and keep earlier prompts byte-identical so the server prefix cache is reused (default).",
                "sliding": "Re-clip tool outputs as they age: more recent detail, more cache misses.",
            }),
        SettingSpec(
            "prompt-cut-old-tool-chars", "prompt_cut_old_tool_chars", "int",
            prompt_cut.DEFAULT_OLD_TOOL_CHARS, cache="prompt",
            label="Old tool output chars",
            help="Characters kept from each old tool output in a cut request."),
        SettingSpec(
            "prompt-cut-recent-tool-chars", "prompt_cut_recent_tool_chars", "int",
            prompt_cut.DEFAULT_RECENT_TOOL_CHARS, cache="prompt",
            label="Recent tool output chars",
            help="Characters kept from recent tool outputs in a sliding-mode cut request."),
        SettingSpec(
            "prompt-cut-keep-tool-messages", "prompt_cut_keep_tool_messages",
            "int", prompt_cut.DEFAULT_KEEP_TOOL_MESSAGES, cache="prompt",
            label="Tool outputs kept intact",
            help="How many of the newest tool outputs are left unclipped."),
        SettingSpec(
            "enable-shell", "enable_shell", "bool", False, cache="tools",
            label="Shell execution",
            help="Allow run_shell_command. Destructive commands are still refused and risky ones ask for confirmation."),
        SettingSpec(
            "full-file-access", "full_file_access", "bool", False, cache="prompt",
            label="Full File Access Mode",
            help="Allow file tools and shell working directories to access paths outside --allowed-dir (useful on SSH hosts). Shell safety and permission prompts still apply."),
        SettingSpec(
            "enable-subagents", "enable_subagents", "bool", False, cache="tools",
            label="Sub-agents",
            help="Expose built-in sub-agent tools that delegate work to nested sessions."),
        SettingSpec(
            "enable-skills", "enable_skills", "bool", False, cache="tools",
            label="Skills",
            help="Expose .mini skills tools, including run_skill (Python execution in the skill directory)."),
        SettingSpec(
            "sudo", "sudo", "bool", False,
            label="Sudo mode",
            help="Skip permission prompts for non-destructive tool calls. DENY-tier commands are still blocked."),
        SettingSpec(
            "ask-permission", "ask_permission", "bool", False,
            label="Ask permission",
            help="Ask for approval before every tool call."),
        SettingSpec(
            "background", "background", "bool", False, cache="tools",
            label="Background tasks",
            help="Allow long-running shell commands and sub-agents via the background tool."),
        SettingSpec(
            "tool-timeout", "tool_timeout", "int", DEFAULT_TOOL_TIMEOUT,
            label="Tool timeout (seconds)",
            help="Wall-clock limit for a single tool call. When a shell command times out, mini-code offers to raise this through 300s and 600s (capped at 600s)."),
        SettingSpec(
            "llm-timeout", "llm_timeout", "int", DEFAULT_HTTP_TIMEOUT,
            label="LLM timeout (seconds)",
            help="HTTP timeout for model server requests (reasoning models can be slow)."),
        SettingSpec(
            "runtime-strategy", "runtime_strategy", "choice",
            recovery.DEFAULT_RUNTIME_STRATEGY,
            choices=recovery.RUNTIME_STRATEGIES,
            label="Recovery strategy",
            help="How the loop reacts when a tool call fails repeatedly.",
            choice_help={
                "normal": "No automatic recovery prompts.",
                "prompt-change": "After 3 consecutive failures, prompt the model to rethink its approach.",
                "prompt-change-plan": "Same as prompt-change, and also start a fresh plan for the current goal.",
            }),
        SettingSpec(
            "dynamic-todo-tracking", "dynamic_todo_tracking", "bool", False,
            cache="tools",
            label="Todo tracking",
            help="Expose todo_write / todo_update / todo_list backed by a session-local todo list."),
        SettingSpec(
            "auto-mode", "auto_mode", "bool", False,
            label="Auto mode",
            help="Keep calling the model through tool steps until no tool calls remain."),
        SettingSpec(
            "scratchpad", "scratchpad", "bool", False, cache="prompt",
            label="Scratchpad",
            help="Give the agent .mini/SCRATCHPAD.md and permission to create scratch files."),
        SettingSpec(
            "display-mode", "display_mode", "choice", "normal",
            choices=("normal", "verbose", "collapsed"),
            label="Display mode",
            help="How much of the agent's working is shown.",
            choice_help={
                "normal": "Show user/assistant turns plus compact tool summaries, warnings and errors.",
                "verbose": "Show full tool parameters/results, informational notes and token usage.",
                "collapsed": "Show one live workings line that overwrites itself as work proceeds, then only the text output.",
            }),
    )

SPECS = _specs()
BY_NAME = {spec.name: spec for spec in SPECS}
ALIASES = {spec.attr: spec.name for spec in SPECS}
ALIASES.update({"skills": "enable-skills", "subagents": "enable-subagents",
                "ask_permission": "ask-permission",
                "verbose": "display-mode"})


def schema():
    """Return a JSON-serialisable description of every setting + group."""
    ordered = []
    by_attr = {spec.attr: spec for spec in SPECS}
    for title, attrs in SETTINGS_GROUPS:
        rows = []
        for name in attrs:
            spec = by_attr.get(name) or BY_NAME[name]
            rows.append({
                "name": spec.name,
                "attr": spec.attr,
                "kind": spec.kind,
                "default": spec.default,
                "choices": list(spec.choices),
                "choice_help": dict(spec.choice_help),
                "mutable": spec.mutable,
                "cache": spec.cache,
                "label": spec.label or spec.name,
                "help": spec.help,
            })
        ordered.append({"name": title, "settings": rows})
    return {
        "version": SETTINGS_VERSION,
        "groups": ordered,
        "immutable": [{"name": name, "label": label}
                      for name, label in IMMUTABLE],
        "presets": {"all": sorted(ALL_PRESET), "super": sorted(SUPER_PRESET)},
    }


def load_settings_file(session_dir):
    """Load a session's settings.json (missing/corrupt -> defaults)."""
    return Settings.load(session_dir)


def save_settings_file(session_dir, value):
    """Persist a Settings instance to session_dir and return settings.json."""
    if not isinstance(value, Settings):
        value = Settings.load(session_dir)
    return value.save(session_dir)

#: Settings that require a new process/session and are shown by /settings.
IMMUTABLE = (
    ("tui", "fixed-screen UI"),
    ("allowed-dir", "file-tool sandbox"),
    ("cache-dir", "session storage"),
    ("session-namespace", "session storage suffix (.mini-<name>)"),
    ("restore-session", "restore target"),
    ("load-last-session", "resume mode"),
    ("prompt", "initial prompt"),
    ("system-prompt", "custom system prompt"),
    ("agent-md", "extra agent instructions"),
)

#: The settings equivalent of the CLI ``--all`` preset.
ALL_PRESET = {
    "plan": True,
    "enable_subagents": True,
    "enable_shell": True,
    "enable_skills": True,
    "auto_mode": True,
    "sudo": True,
    "background": True,
}

#: The kitchen-sink behaviour preset: feature flags plus the preferred
#: planning, verification and recovery choices. It deliberately leaves the
#: model, URL, API key and generation/context values untouched.
SUPER_PRESET = {
    "plan": True,
    "plan_strategy": planning.PLAN_VERIFY2,
    "strict_verify": True,
    "allow_nudge": False,
    "nudge_limit": 1,
    "compaction_strategy": compaction_mod.DEFAULT_COMPACTION_STRATEGY,
    "enable_shell": True,
    "enable_subagents": True,
    "enable_skills": True,
    "sudo": True,
    "ask_permission": False,
    "background": True,
    "tool_timeout": DEFAULT_TOOL_TIMEOUT,
    "llm_timeout": DEFAULT_HTTP_TIMEOUT,
    "display_mode": "normal",
    "runtime_strategy": recovery.PROMPT_CHANGE,
    "dynamic_todo_tracking": True,
    "auto_mode": True,
    "scratchpad": False,
}


def _bool_value(raw):
    text = str(raw).strip().lower()
    if text in ("on", "true", "yes", "y", "1"):
        return True
    if text in ("off", "false", "no", "n", "0"):
        return False
    raise ValueError("expected on/off, true/false or 1/0")


def parse_value(spec: SettingSpec, raw):
    """Parse a user-supplied value for ``spec``; raises ValueError."""
    if spec.kind == "bool":
        return _bool_value(raw)
    if spec.kind == "int":
        value = int(str(raw).strip())
        if value < 0:
            raise ValueError("must be >= 0")
        return value
    if spec.kind == "float":
        value = float(str(raw).strip())
        if value < 0:
            raise ValueError("must be >= 0")
        return value
    if spec.kind == "choice":
        text = str(raw).strip().lower()
        if spec.name == "display-mode":
            legacy = {
                "on": "verbose", "true": "verbose", "yes": "verbose",
                "y": "verbose", "1": "verbose",
                "off": "normal", "false": "normal", "no": "normal",
                "n": "normal", "0": "normal",
            }
            text = legacy.get(text, text)
        if text not in spec.choices:
            raise ValueError("choose one of: " + ", ".join(spec.choices))
        return text
    return str(raw).strip()


def format_value(spec: SettingSpec, value):
    if spec.name == "api-key":
        if not value:
            return "(not set)"
        return value[:3] + "…" + value[-4:] if len(value) > 8 else "***"
    if value is None:
        return "(derived)"
    if spec.kind == "bool":
        return "on" if value else "off"
    return str(value)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _atomic_write(path, text):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, mode=0o700, exist_ok=True)
    try:
        os.chmod(directory, 0o700)
    except OSError:
        pass
    fd, tmp = tempfile.mkstemp(prefix=".settings-", suffix=".tmp", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


@dataclass
class Settings:
    """The values for one session, plus the resolved API-key reference."""

    values: dict[str, Any] = field(default_factory=dict)
    api_key: str = ""
    api_key_env: str = ""
    persist_api_key: bool = False
    #: Stored keys, keyed by ``url|model``. Values may be in memory only when
    #: the user declined to persist them; ``persisted_key_ids`` decides what
    #: ``save`` writes. Environment references are not secrets and are always
    #: persisted as a reference.
    api_keys: dict[str, str] = field(default_factory=dict)
    api_key_envs: dict[str, str] = field(default_factory=dict)
    persisted_key_ids: set[str] = field(default_factory=set)
    #: True when the active key was supplied explicitly (CLI/typed) in this
    #: process, so selecting a model must keep it rather than replace it with
    #: an older stored key for that model.
    key_entered: bool = False
    #: True when the wizard already displayed the key prompt in this run (so a
    #: skip is not immediately followed by the same question again).
    key_asked: bool = False
    enabled: bool = True
    #: Set when the startup wizard already asked this process, so the
    #: new-session path does not ask the same questions a second time.
    startup_asked: bool = False
    #: Whether the model came from an explicit ``--model`` (not a saved value).
    model_explicit: bool = False

    def __post_init__(self):
        for spec in SPECS:
            self.values.setdefault(spec.attr, spec.default)

    # -- API keys by endpoint/model ---------------------------------------
    def key_for(self, url=None, model=None):
        """Return ``(key, env_name, persisted)`` for one endpoint/model."""
        url = self.values.get("url") if url is None else url
        model = self.values.get("model") if model is None else model
        kid = key_id(url, model)
        env = self.api_key_envs.get(kid, "")
        if env:
            return os.environ.get(env, ""), env, False
        key = self.api_keys.get(kid, "")
        return key, "", kid in self.persisted_key_ids

    def remember_key(self, url=None, model=None):
        """Associate the currently active key with one endpoint/model."""
        url = self.values.get("url") if url is None else url
        model = self.values.get("model") if model is None else model
        kid = key_id(url, model)
        if self.api_key_env:
            self.api_key_envs[kid] = self.api_key_env
            self.api_keys.pop(kid, None)
            self.persisted_key_ids.discard(kid)
        elif self.api_key:
            self.api_keys[kid] = self.api_key
            self.api_key_envs.pop(kid, None)
            if self.persist_api_key:
                self.persisted_key_ids.add(kid)
            else:
                self.persisted_key_ids.discard(kid)

    def use_key(self, key, env_name="", persist=False):
        """Make ``key`` active and remember it for the current model."""
        self.api_key = str(key or "")
        self.api_key_env = str(env_name or "")
        self.persist_api_key = bool(persist and self.api_key
                                    and not self.api_key_env)
        self.key_entered = bool(self.api_key)
        self.remember_key()

    def load_key_for(self, url=None, model=None):
        """Load a stored key for one endpoint/model; False if none exists."""
        key, env, persisted = self.key_for(url, model)
        if not key and not env:
            return False
        self.api_key = key
        self.api_key_env = env
        self.persist_api_key = persisted
        self.key_entered = False
        return True

    def find_key_for_url(self, url):
        """Return any stored ``(key, env, persisted)`` for one endpoint.

        Used to query a provider's model list before the model (and therefore
        the exact per-model key) has been chosen.
        """
        prefix = f"{str(url or '').rstrip('/')}|"
        for kid, key in self.api_keys.items():
            if kid.startswith(prefix) and key:
                return key, "", kid in self.persisted_key_ids
        for kid, env in self.api_key_envs.items():
            if kid.startswith(prefix):
                key = os.environ.get(env, "")
                if key:
                    return key, env, False
        return "", "", False

    def forget_key(self, url=None, model=None):
        """Drop the stored key for one endpoint/model."""
        kid = key_id(
            self.values.get("url") if url is None else url,
            self.values.get("model") if model is None else model)
        self.api_keys.pop(kid, None)
        self.api_key_envs.pop(kid, None)
        self.persisted_key_ids.discard(kid)

    def key_is_valid(self, timeout=MODEL_CHECK_TIMEOUT):
        """Probe the active key: True/False, or None when unknown."""
        if not self.api_key:
            return None
        url = self.values.get("url") or DEFAULT_MODEL_URL
        return utils.probe_api_key(url, self.api_key, timeout=timeout)

    def reset_to_defaults(self):
        """Reset ordinary settings to their built-in defaults.

        The connection/credentials are deliberately kept: the model, URL and
        API key survive a reset (and the per-model key archive remains intact).
        """
        for spec in SPECS:
            if spec.attr in ("api_key", "model", "url"):
                continue
            self.values[spec.attr] = spec.default
        # The kept key is an explicit part of the reset, so a subsequent
        # model/url edit must not replace or clear it.
        self.key_entered = bool(self.api_key or self.api_key_env)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_args(cls, args):
        values = {}
        for spec in SPECS:
            if spec.attr == "api_key":
                continue
            value = getattr(args, spec.attr, spec.default)
            if spec.attr == "display_mode":
                raw_mode = getattr(args, "display_mode", None)
                if raw_mode in spec.choices:
                    value = raw_mode
                else:
                    value = ("verbose" if getattr(args, "verbose", False)
                             else spec.default)
            # ``None`` is the runtime "plan mode off" marker; the setting
            # itself keeps the concrete strategy that plan mode would use.
            if spec.attr == "plan_strategy" and value is None:
                value = spec.default
            values[spec.attr] = value
        if getattr(args, "plan_strategy", None):
            values["plan"] = True
        key = getattr(args, "api_key", None) or ""
        env_name = ""
        if not key:
            key = os.environ.get("MINI_CODE_API_KEY", "")
            if key:
                env_name = "MINI_CODE_API_KEY"
        result = cls(values=values)
        if key:
            result.use_key(key, env_name=env_name)
        result.model_explicit = bool(getattr(args, "model", None))
        return result

    @classmethod
    def load(cls, session_dir):
        """Load a session's settings; a missing/corrupt file yields defaults."""
        path = os.path.join(session_dir, SETTINGS_FILENAME)
        payload = _read_json(path)
        if not payload:
            return cls()
        values = payload.get("values")
        if not isinstance(values, dict):
            return cls()
        result = cls()
        for spec in SPECS:
            if spec.attr == "api_key":
                continue
            if spec.attr in values:
                try:
                    result.values[spec.attr] = parse_value(spec, values[spec.attr])
                except (TypeError, ValueError):
                    pass
        # Older settings.json files stored a boolean "verbose"; migrate it.
        if "display_mode" not in values and "verbose" in values:
            try:
                result.values["display_mode"] = (
                    "verbose" if _bool_value(values["verbose"]) else "normal")
            except (TypeError, ValueError):
                pass

        api_keys = payload.get("api_keys")
        if isinstance(api_keys, dict):
            result.api_keys = {
                str(kid): str(key) for kid, key in api_keys.items() if key}
            result.persisted_key_ids = set(result.api_keys)
        api_key_envs = payload.get("api_key_envs")
        if isinstance(api_key_envs, dict):
            result.api_key_envs = {
                str(kid): str(env) for kid, env in api_key_envs.items() if env}
        for kid in list(result.api_key_envs):
            if kid in result.api_keys:
                # A concrete key is stronger than an environment reference.
                result.api_key_envs.pop(kid)

        result.load_key_for()
        result.key_entered = False
        return result

    def save(self, session_dir):
        """Persist this session's settings with mode 0600."""
        if not self.enabled:
            return None
        # Keys are remembered when supplied/loaded; save only persists the
        # entries the user opted to write. Re-associating the active key here
        # would copy an explicit CLI key onto whatever model is current.
        # ``api_key`` is not an ordinary value: it lives only in the per-model
        # maps, so never write whatever the active in-memory value happens to
        # be into ``values``.
        payload = {"version": SETTINGS_VERSION,
                   "values": {attr: value for attr, value in self.values.items()
                              if attr != "api_key"}}
        literal = {kid: key for kid, key in self.api_keys.items()
                   if kid in self.persisted_key_ids and key}
        envs = {kid: env for kid, env in self.api_key_envs.items() if env}
        if literal:
            payload["api_keys"] = literal
        if envs:
            payload["api_key_envs"] = envs
        path = os.path.join(session_dir, SETTINGS_FILENAME)
        _atomic_write(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return path

    # -- merge ------------------------------------------------------------
    @classmethod
    def resolve(cls, args, saved=None, keep_saved_values=True):
        """Merge CLI, environment and the previous session's settings.

        ``keep_saved_values=False`` still imports the saved per-model API-key
        map but resets every ordinary value to its default (a new session).
        """
        saved = saved or cls()
        result = cls()
        result.api_keys = dict(saved.api_keys)
        result.api_key_envs = dict(saved.api_key_envs)
        result.persisted_key_ids = set(saved.persisted_key_ids)
        result.model_explicit = bool(getattr(args, "model", None))
        explicit = {
            "model": result.model_explicit,
            "url": getattr(args, "url", DEFAULT_MODEL_URL) != DEFAULT_MODEL_URL,
            "temperature": getattr(args, "temperature", DEFAULT_TEMPERATURE)
            != DEFAULT_TEMPERATURE,
            "max_tokens": getattr(args, "max_tokens", None) is not None,
            "max_context_tokens": getattr(args, "max_context_tokens", None)
            is not None,
            "compaction_strategy": getattr(
                args, "compaction_strategy",
                compaction_mod.DEFAULT_COMPACTION_STRATEGY)
            != compaction_mod.DEFAULT_COMPACTION_STRATEGY,
            "plan_strategy": getattr(args, "plan_strategy", None) is not None,
            "nudge_limit": getattr(args, "nudge_limit", 1) != 1,
            "tool_timeout": getattr(args, "tool_timeout", DEFAULT_TOOL_TIMEOUT)
            != DEFAULT_TOOL_TIMEOUT,
            "llm_timeout": getattr(args, "llm_timeout", DEFAULT_HTTP_TIMEOUT)
            != DEFAULT_HTTP_TIMEOUT,
            "prompt_cut_tokens": getattr(args, "prompt_cut_tokens", 0)
            not in (0, None),
            "prompt_cut_mode": getattr(
                args, "prompt_cut_mode", prompt_cut.DEFAULT_CUT_MODE)
            != prompt_cut.DEFAULT_CUT_MODE,
            "prompt_cut_old_tool_chars": getattr(
                args, "prompt_cut_old_tool_chars",
                prompt_cut.DEFAULT_OLD_TOOL_CHARS)
            != prompt_cut.DEFAULT_OLD_TOOL_CHARS,
            "prompt_cut_recent_tool_chars": getattr(
                args, "prompt_cut_recent_tool_chars",
                prompt_cut.DEFAULT_RECENT_TOOL_CHARS)
            != prompt_cut.DEFAULT_RECENT_TOOL_CHARS,
            "prompt_cut_keep_tool_messages": getattr(
                args, "prompt_cut_keep_tool_messages",
                prompt_cut.DEFAULT_KEEP_TOOL_MESSAGES)
            != prompt_cut.DEFAULT_KEEP_TOOL_MESSAGES,
            "verify_context_tokens": getattr(args, "verify_context_tokens", 0)
            not in (0, None),
            "runtime_strategy": getattr(
                args, "runtime_strategy", recovery.DEFAULT_RUNTIME_STRATEGY)
            != recovery.DEFAULT_RUNTIME_STRATEGY,
            "display_mode": bool(getattr(args, "_display_mode_explicit", False))
            or getattr(args, "display_mode", None) not in (None, "normal")
            or bool(getattr(args, "verbose", False)),
        }
        for spec in SPECS:
            if spec.attr == "api_key":
                continue
            if spec.kind == "bool":
                cli = getattr(args, spec.attr, spec.default)
                if cli:
                    result.values[spec.attr] = True
                elif keep_saved_values and spec.attr in saved.values:
                    result.values[spec.attr] = saved.values[spec.attr]
                else:
                    result.values[spec.attr] = spec.default
            elif explicit.get(spec.attr):
                if spec.attr == "display_mode":
                    mode = getattr(args, "display_mode", None)
                    if mode not in spec.choices:
                        mode = "verbose" if getattr(args, "verbose", False) else "normal"
                    result.values[spec.attr] = mode
                else:
                    result.values[spec.attr] = getattr(args, spec.attr)
            elif keep_saved_values and spec.attr in saved.values:
                value = saved.values[spec.attr]
                if spec.attr == "plan_strategy" and value is None:
                    value = spec.default
                result.values[spec.attr] = value
            else:
                result.values[spec.attr] = spec.default

        # An explicit --plan-strategy implies plan mode, matching the CLI
        # parser. A *saved* strategy does not: plan mode is its own on/off
        # setting, and the strategy stays stored while plan mode is off.
        if explicit.get("plan_strategy"):
            result.values["plan"] = True

        # API key: CLI > environment > stored key for this url/model > empty.
        url = result.values.get("url")
        model = result.values.get("model")
        if getattr(args, "api_key", None):
            result.use_key(str(args.api_key))
        else:
            env_name = "MINI_CODE_API_KEY"
            env_key = os.environ.get(env_name, "")
            if env_key:
                result.use_key(env_key, env_name=env_name)
            else:
                saved_key, saved_env, saved_persist = saved.key_for(url, model)
                if saved_key or saved_env:
                    result.use_key(saved_key, saved_env, saved_persist)
                    result.key_entered = False
        return result

    def apply_to_args(self, args):
        for spec in SPECS:
            if spec.attr == "api_key":
                continue
            # max-tokens is derived from the model when the user did not set it.
            # A settings snapshot stores None in that case; do not overwrite an
            # already resolved session value with None.
            if (spec.attr == "max_tokens"
                    and self.values.get(spec.attr) is None
                    and getattr(args, "max_tokens", None) is not None):
                continue
            if spec.attr == "plan_strategy" and not self.values.get("plan"):
                # None is the "plan mode off" marker the parser/loop already
                # understand; a stored default must not silently turn plan mode
                # on for every session.
                setattr(args, "plan_strategy", None)
                continue
            setattr(args, spec.attr, self.values.get(spec.attr, spec.default))
        mode = self.values.get("display_mode", "normal")
        if mode not in ("normal", "verbose", "collapsed"):
            mode = "normal"
        args.display_mode = mode
        args.verbose = mode == "verbose"
        args.api_key = self.api_key or None
        return args

    def capture_from_args(self, args):
        """Refresh values after the session resolved derived values.

        ``plan_strategy`` is deliberately not recaptured: the runtime uses
        ``None`` there to mean "plan mode is off", while the setting itself
        keeps the strategy that will be used when plan mode is enabled. Without
        this the UI showed the strategy as ``(derived)`` even though it has a
        concrete value.
        """
        for spec in SPECS:
            if spec.attr in ("api_key", "max_tokens", "plan_strategy"):
                continue
            setattr_value = getattr(args, spec.attr, spec.default)
            self.values[spec.attr] = setattr_value

    # -- UI ---------------------------------------------------------------
    def rows(self):
        rows = []
        for index, spec in enumerate(SPECS, 1):
            value = self.api_key if spec.name == "api-key" else self.values.get(
                spec.attr, spec.default)
            formatted = format_value(spec, value)
            is_default = value == spec.default
            display = formatted
            # "(not set)" and "(derived)" already say what the value is; a
            # trailing "(default)" there would just be noise.
            if is_default and formatted not in ("(not set)", "(derived)"):
                display += " (default)"
            rows.append({
                "number": index,
                "name": spec.name,
                "value": formatted,
                "display": display,
                "is_default": is_default,
                "raw": value,
                "mutable": spec.mutable,
                "cache": spec.cache,
                "group": GROUP_BY_ATTR.get(spec.attr, "Other"),
                "label": spec.label or spec.name,
                "help": spec.help,
                "choice_help": dict(spec.choice_help),
                "spec": spec,
            })
        return rows

    def by_number(self, number):
        for row in self.rows():
            if row["number"] == int(number):
                return row
        raise ValueError(f"no setting number {number}")


def interactive_startup(args):
    """Whether startup may ask the user questions.

    A one-shot ``--prompt`` run, a non-TTY (pipes, CI) and ``--no-settings``
    must never block on input.
    """
    if getattr(args, "protocol", False) or getattr(args, "list_sessions", False):
        return False
    return (args.prompt is None and sys.stdin.isatty()
            and not getattr(args, "no_settings", False))


def _source_session(args):
    if getattr(args, "restore_session", None):
        return resolve_session_dir(args.restore_session, args.cache_dir)
    return find_last_session_dir(args.allowed_dir)


def _ask(console, prompt_text):
    answer = console.read_line(prompt_text)
    return "" if answer is None else answer.strip()


DEEPSEEK_URL = "https://api.deepseek.com"

#: Stable DeepSeek model aliases used when ``/v1/models`` cannot be queried
#: (for example before an API key is entered).
DEEPSEEK_MODELS = ("deepseek-chat", "deepseek-reasoner")

def _provider_index(settings):
    """Map the configured URL to the wizard's 1-based provider choice."""
    url = str(settings.values.get("url") or DEFAULT_MODEL_URL).rstrip("/")
    if url == str(DEFAULT_MODEL_URL).rstrip("/"):
        return 1
    if url == DEEPSEEK_URL.rstrip("/"):
        return 2
    return 3


def model_is_valid(settings, timeout=MODEL_CHECK_TIMEOUT):
    """Whether the configured model is still advertised by its server.

    ``True`` also means "could not check": if the probe fails (server down,
    no key, network error) the saved model is kept rather than nagging the
    user every startup. A reachable server that does not list the model is
    the case that re-opens the provider/model question.
    """
    model = settings.values.get("model")
    if not model:
        return False
    url = str(settings.values.get("url") or DEFAULT_MODEL_URL)
    served = utils.list_served_models(
        url, api_key=settings.api_key or None, timeout=timeout)
    if served is None:
        return True
    return model in served


def _ask_key(console, settings, provider):
    """Prompt for a key and ask whether to persist it (default: no).

    Returns True when a key is available afterwards.
    """
    if provider == "localhost" and not settings.api_key:
        # Local vLLM normally ignores the key; an env/CLI key is optional.
        return False
    if settings.api_key:
        return True
    if provider == "deepseek":
        console.note(
            "DeepSeek API key: create one at "
            "https://platform.deepseek.com/api_keys or set "
            "MINI_CODE_API_KEY.", "info")
        prompt = "DeepSeek API key (hidden; Enter to skip): "
    else:
        console.note(
            "API key for this server (leave blank if it does not need one).",
            "info")
        prompt = "API key (hidden; Enter to skip): "
    # ``read_secret`` masks the typed value in the fixed TUI and uses getpass
    # on the ordinary console.
    settings.key_asked = True
    key = console.read_secret(prompt)
    if key is None:
        return False
    key = key.strip()
    if not key:
        return False
    answer = _ask(
        console,
        "Store this key? Type 'y' to write it to settings.json (mode 0600), "
        "or Enter to keep it in memory for this session only: ").lower()
    settings.use_key(key, persist=answer in ("y", "yes"))
    return True


def _deepseek_model_choices(settings):
    """Live DeepSeek model ids, falling back to the stable aliases."""
    api_key = settings.api_key
    if not api_key:
        api_key, _env, _persisted = settings.find_key_for_url(DEEPSEEK_URL)
    served = utils.list_served_models(
        DEEPSEEK_URL, api_key=api_key or None,
        timeout=MODEL_CHECK_TIMEOUT)
    models = []
    for name in list(served or ()) + list(DEEPSEEK_MODELS):
        if name and name not in models:
            models.append(name)
    return models


def _ask_deepseek_model(settings, console):
    """Ask which DeepSeek model to use, preferring the live served list."""
    models = _deepseek_model_choices(settings)
    current = settings.values.get("model")
    default = models.index(current) + 1 if current in models else 1
    choice = console.choose("DeepSeek model to use", models, default=default)
    if choice is None:
        settings.values["model"] = current or models[0]
    else:
        settings.values["model"] = models[choice - 1]


def provider_name(settings):
    return {1: "localhost", 2: "deepseek", 3: "custom"}[
        _provider_index(settings)]


def _finish_key_for_model(settings, console, provider, ask_if_missing=True):
    """Load/remember the key for the selected model and check it.

    A key entered in this wizard (or supplied by the CLI/environment) belongs
    to the selected model. Otherwise a key stored for that exact endpoint/model
    is loaded. When no key exists yet, ``ask_if_missing`` controls whether the
    user is prompted here (DeepSeek already asked before the model list).
    """
    if settings.key_entered:
        # A key supplied in this run belongs to the model just selected.
        settings.remember_key()
    elif settings.load_key_for():
        # A stored key exists for this exact endpoint/model.
        pass
    else:
        # Do not silently reuse another model's key.
        settings.api_key = ""
        settings.api_key_env = ""
        settings.persist_api_key = False
    if ask_if_missing and not (settings.api_key or settings.api_key_env):
        _ask_key(console, settings, provider)
    _validate_key(console, settings, provider)


def _validate_key(console, settings, provider):
    """Reject-and-retry an API key that the server explicitly refuses."""
    if not settings.api_key:
        return
    for attempt in range(3):
        valid = settings.key_is_valid()
        if valid is not False:
            return
        if attempt == 2:
            console.note(
                "The API key is still rejected; continuing with it.", "warn")
            return
        console.note(
            "That API key was rejected by the server. Enter it again, or "
            "press Enter to skip.", "warn")
        settings.forget_key()
        settings.api_key = ""
        settings.api_key_env = ""
        settings.persist_api_key = False
        if not _ask_key(console, settings, provider):
            return
        settings.remember_key()


def first_run(settings, console):
    """Ask only the minimum questions for a new (or invalidated) model setup.

    The current provider is the default, so re-asking after an invalid model
    only needs Enter when the provider itself is unchanged.
    """
    current_url = str(settings.values.get("url") or DEFAULT_MODEL_URL)
    current_model = settings.values.get("model")
    default_provider = _provider_index(settings)
    # ``choose`` renders the numbered list on the plain console and an
    # arrow-key overlay inside the fixed TUI.
    choice = console.choose(
        "First-run settings: choose a model provider",
        ["localhost", "deepseek", "custom URL"],
        default=default_provider,
    ) or default_provider
    if choice == 1:
        settings.values["url"] = DEFAULT_MODEL_URL
        settings.values["model"] = None
        detected = utils.determine_vllm_model(
            DEFAULT_MODEL_URL, timeout=10)
        if detected:
            settings.values["model"] = detected
            console.note(f"Detected local model: {detected}", "ok")
        else:
            console.note("No local model detected; set model later with /settings.",
                         "warn")
        _finish_key_for_model(settings, console, "localhost")
    elif choice == 2:
        settings.values["url"] = DEEPSEEK_URL
        # Choose the model first: a stored key for that model can then be
        # loaded without asking. The live list is queried with any stored
        # DeepSeek key, or the stable aliases are offered when none exists.
        _ask_deepseek_model(settings, console)
        _finish_key_for_model(settings, console, "deepseek")
    else:
        settings.values["url"] = (
            _ask(console, f"URL [{current_url}]: ") or current_url)
        label = current_model or "server default"
        settings.values["model"] = (
            _ask(console, f"Model [{label}]: ") or current_model)
        _finish_key_for_model(settings, console, "custom")
    return settings


def resolve_for_startup(args, console=None, source_dir=_AUTO_SOURCE,
                        new_session=False, ask=None, keep_saved_values=True):
    """Load previous settings, fill missing values, and apply them to ``args``.

    This runs only after the user has chosen to resume or start a session, so
    nothing here can print or prompt before the resume offer. ``source_dir``
    selects the settings to import; the sentinel keeps the old
    "restore target or last session" behavior. ``new_session`` asks the
    provider/model questions from scratch. ``ask=False`` loads/merges settings
    without any interactive wizard (background sessions, --prompt, CI).
    """
    console = console or ui.console
    if getattr(args, "no_settings", False):
        settings = Settings.from_args(args)
        settings.enabled = False
        settings.apply_to_args(args)
        return settings

    if source_dir is _AUTO_SOURCE:
        source = _source_session(args)
    else:
        source = source_dir
    saved = Settings.load(source) if source else Settings()
    settings = Settings.resolve(args, saved,
                                keep_saved_values=keep_saved_values)

    interactive = (interactive_startup(args) if ask is None else bool(ask))
    if interactive and new_session and not settings.model_explicit:
        # A new session always re-asks the provider/model, importing the other
        # settings from the previous session.
        first_run(settings, console)
        settings.startup_asked = True
    else:
        missing_model = not (settings.values.get("model")
                             or settings.values.get("url")
                             != DEFAULT_MODEL_URL)
        invalid_model = False
        # An explicit --model is authoritative; do not second-guess it (and
        # avoid an extra network probe on a normal CLI run).
        if (interactive and not new_session and not missing_model
                and not getattr(args, "model", None)):
            invalid_model = not model_is_valid(settings)
        if interactive and not new_session and (missing_model or invalid_model):
            if invalid_model:
                console.note(
                    f"Model {settings.values.get('model')!r} is not served at "
                    f"{settings.values.get('url')}; choosing again.", "warn")
            first_run(settings, console)
            settings.startup_asked = True
        elif (interactive
              and settings.values.get("url") != DEFAULT_MODEL_URL
              and not settings.api_key):
            _ask_key(console, settings, "custom")
    if interactive and not settings.startup_asked:
        # The model is now chosen (selected above, or loaded from the session
        # being restored): only now check the key found for it.
        _validate_key(console, settings, provider_name(settings))

    settings.apply_to_args(args)
    return settings
