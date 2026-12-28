"""mini_code_cli.config — process-wide default settings.

Kept in one small module so every other module (the agent loop, persistence,
the tool runner, sub-agents, ...) can share the same defaults without importing
each other and creating import cycles.
"""
import os
from typing import NamedTuple

# Where session histories live on disk by default.
DEFAULT_CACHE_LOCATION = os.path.expanduser("~/.cache/mini/sessions/")

# Directory (relative to --allowed-dir) holding the agent's own bookkeeping:
# the latest-session pointer (``.mini/last_session.json``) and, by default, the
# ``--skills`` folder. One name, so the two features share a single directory
# exactly like they always have -- the pointer is a dedicated file, so they
# never collide.
SESSION_DIRNAME = ".mini"

# The LLM server the CLI talks to by default (a local vLLM/SGLang endpoint).
DEFAULT_MODEL_URL = "http://0.0.0.0:30000"

# Sampling + operational defaults.
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOOL_TIMEOUT = 120     # seconds before a single tool call is aborted
TOOL_TIMEOUT_STEPS = (120, 300, 600)  # offered increases after a shell timeout
TOOL_TIMEOUT_MAX = TOOL_TIMEOUT_STEPS[-1]
DEFAULT_HTTP_TIMEOUT = 500     # seconds before an LLM HTTP request is aborted


def next_tool_timeout(current):
    """Return the next shell-timeout offer above *current*, or ``None`` at the cap."""
    try:
        value = int(current or 0)
    except (TypeError, ValueError):
        value = 0
    for step in TOOL_TIMEOUT_STEPS:
        if value < step:
            return step
    return None

# History compaction is triggered by how full the *context window* is -- and by
# nothing else. The number of messages is deliberately NOT a trigger: it is a
# poor proxy for what makes a request fail (a handful of large tool outputs can
# overflow a window that a hundred short turns would not), and a message-count
# cap compacts healthy conversations early for no reason.


# ---------------------------------------------------------------------------
# context windows / compaction budget
# ---------------------------------------------------------------------------
#
# Approximate *context window* sizes, in tokens, for the model families this CLI
# is likely to talk to (a local vLLM/SGLang server, or a hosted endpoint).
#
# These are deliberately round, published figures rather than exact tokenizer
# limits: the value is only used to decide when to compact, and the resolution
# below subtracts the reserved output tokens *and* a safety margin before using
# it, so a small inaccuracy costs an early (cheap) summary rather than a failed
# request. A model that is not listed falls back to ``DEFAULT_CONTEXT_TOKENS``,
# which is deliberately conservative: a quantized local checkpoint with an
# unknown window is far more likely to be 32k than 200k.
MODEL_CONTEXT_WINDOWS = {
    # -- OpenAI -----------------------------------------------------------
    "gpt-4.1": 1_047_576,
    "gpt-4o": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-3.5-turbo": 16_385,
    "o4-mini": 200_000,
    "o3": 200_000,
    "o1": 200_000,
    # -- Anthropic --------------------------------------------------------
    "claude-sonnet-4": 200_000,
    "claude-opus-4": 200_000,
    "claude-3-7": 200_000,
    "claude-3-5": 200_000,
    "claude-3": 200_000,
    "claude-4": 200_000,
    "claude-2": 100_000,
    # -- Qwen (the common local workhorse) --------------------------------
    "qwen3": 131_072,
    "qwen2.5": 131_072,
    "qwen2": 32_768,
    "qwen1.5": 32_768,
    # -- Meta Llama -------------------------------------------------------
    "llama-3.3": 131_072,
    "llama-3.2": 131_072,
    "llama-3.1": 131_072,
    "llama-3": 8_192,
    "llama-2": 4_096,
    "codellama": 16_384,
    # -- DeepSeek ---------------------------------------------------------
    # V4 and its Flash/Pro variants advertise (and ship a HF config with) a
    # 1,048,576-token window. The V2/V3/R1 generation uses 163,840.
    "deepseek-v4.1": 1_048_576,
    "deepseek-v4": 1_048_576,
    "deepseek-flash": 1_048_576,
    "deepseek-pro": 1_048_576,
    "deepseek-v3.2": 163_840,
    "deepseek-v3": 163_840,
    "deepseek-r1": 163_840,
    "deepseek-coder-v2": 163_840,
    "deepseek-coder": 16_384,
    "deepseek-v2": 163_840,
    # Unknown/legacy DeepSeek ids: the previous generation is the conservative
    # default (V4-specific keys above still win by specificity).
    "deepseek": 163_840,
    # -- Mistral ----------------------------------------------------------
    "mixtral": 32_768,
    "mistral": 32_768,
    # -- Google -----------------------------------------------------------
    "gemini-2": 1_048_576,
    "gemini-1.5": 1_048_576,
    "gemini": 32_768,
    # -- other local families ---------------------------------------------
    "command-r": 131_072,
    "internlm": 32_768,
    "phi-4": 16_384,
    "phi-3": 131_072,
    "gemma-2": 8_192,
    "gemma": 8_192,
    # -- other local families ---------------------------------------------
    "ornith-ai/ornith-1.5-397b-fp8" : 250_000,
    "ornith-ai/ornith-1.5-397b" : 250_000,
    "ornith-ai/ornith-1.5-35b-a3b-fp8" : 250_000,
    "ornith-ai/ornith-1.5-35b-a3b" : 250_000,
    "ornith-ai/ornith-1.5-122b-fp8" : 250_000,
    "ornith-ai/ornith-1.5-122b" : 250_000,
}

# Used when the model is unknown / unnamed. Conservative on purpose.
DEFAULT_CONTEXT_TOKENS = 125_000

# How much of the window to keep free for the *reply*. A reply that gets
# truncated mid-tool-call is useless, so this is reserved up front: a request is
# "too big" once the input plus this reserve would not fit.
#
# This is also the CLI's default reply budget. It used to be 8k, which a
# thinking model could spend entirely on reasoning and return no tool call at
# all. 32k matches the output budget Claude Code and current local servers use;
# ``default_max_output_tokens`` clamps it for models with a smaller window.
DEFAULT_MAX_OUTPUT_TOKENS = 32_768
DEFAULT_RESERVED_OUTPUT_TOKENS = DEFAULT_MAX_OUTPUT_TOKENS

# Fraction of the window kept as slack on top of the output reserve, covering
# the gap between our estimate and the model's real tokenizer (tool schemas,
# chat-format boilerplate, ...).
CONTEXT_SAFETY_FRACTION = 0.10

# ... but never let that margin eat a huge window: 10% of 1M would be 100k of
# slack nobody needs.
MAX_SAFETY_MARGIN_TOKENS = 20_000

# A budget below this is unusable (it would compact after every single turn),
# so it is the floor the resolver will never go under.
MIN_COMPACTION_TOKEN_BUDGET = 2_048


class CompactionBudget(NamedTuple):
    """The resolved input-token budget for one session.

    ``token_limit`` is the input size at which compaction triggers,
    ``reserved_output_tokens`` is the headroom kept for the reply (so the
    trigger test is ``input + reserved > token_limit``), ``context_window`` is
    the raw window the limit was derived from, and ``source`` records *why* --
    ``"explicit"`` (``--max-context-tokens``), ``"model"`` (looked up from
    :data:`MODEL_CONTEXT_WINDOWS`) or ``"default"`` (the fallback).
    """

    token_limit: int
    reserved_output_tokens: int
    context_window: int
    source: str


# A lowercase view of the table. Model ids reach us in whatever casing the
# server/API uses (``ornith-ai/Ornith-1.5-35B-A3B``, ``Qwen/Qwen2.5-...``), so
# both the id and the keys are lowercased before matching -- otherwise a mixed
# case key such as the Ornith entries could never be found.
_CONTEXT_WINDOWS_LOWER = {
    str(key).strip().lower(): value
    for key, value in MODEL_CONTEXT_WINDOWS.items()
}

# Longest key first, so ``gpt-4o`` is tested before ``gpt-4`` and
# ``qwen2.5`` before ``qwen2``: a substring match on the *most specific* family
# name is what makes ``Qwen/Qwen2.5-Coder-32B-Instruct`` resolve to 131k rather
# than 32k.
_CONTEXT_KEYS_BY_SPECIFICITY = tuple(
    sorted(_CONTEXT_WINDOWS_LOWER, key=len, reverse=True)
)


def context_window_for(model, default=None):
    """Approximate context window (in tokens) for ``model``, else ``default``.

    Matching is case-insensitive and tolerant of the decorations real model ids
    carry: an exact id wins (``"gpt-4"``), otherwise the most specific family
    name found anywhere in the id is used, so ``"Qwen/Qwen2.5-Coder-32B-Instruct"``
    and ``"claude-3-5-sonnet-20241022"`` both resolve. ``None``/empty input and
    unknown models return ``default`` (never raises).
    """
    if not model:
        return default
    name = str(model).strip().lower()
    if not name:
        return default
    if name in _CONTEXT_WINDOWS_LOWER:
        return _CONTEXT_WINDOWS_LOWER[name]
    for key in _CONTEXT_KEYS_BY_SPECIFICITY:
        if key in name:
            return _CONTEXT_WINDOWS_LOWER[key]
    return default


def default_max_output_tokens(model=None):
    """The default reply budget for ``model``, in tokens.

    Large models get :data:`DEFAULT_MAX_OUTPUT_TOKENS` (32k); a model with a
    smaller published context window gets at most half of it, so a 32k reply
    budget cannot consume a 8k window. Explicit ``--max-tokens`` always wins;
    this only fills in the default when the user did not configure one.
    """
    window = context_window_for(model)
    if not window:
        return DEFAULT_MAX_OUTPUT_TOKENS
    return max(1_024, min(DEFAULT_MAX_OUTPUT_TOKENS, int(window) // 2))


def compaction_budget(model=None, explicit_limit=None, max_output_tokens=None):
    """Resolve the compaction budget for ``model``.

    Precedence, highest first:

    1. ``explicit_limit`` (``--max-context-tokens``) is used verbatim -- the
       user knows their deployment better than any table does;
    2. otherwise the model's context window, minus the reserved output tokens
       and a safety margin;
    3. for an unknown model, :data:`DEFAULT_CONTEXT_TOKENS` stands in for the
       window in (2), so an unlisted local checkpoint still gets a sane limit
       instead of an unbounded one.

    The reserve is ``max_output_tokens`` (``--max-tokens``) when the user capped
    replies, else :data:`DEFAULT_RESERVED_OUTPUT_TOKENS`. It is clamped to half
    the window, so a silly ``--max-tokens`` cannot produce a negative budget,
    and the result never drops below :data:`MIN_COMPACTION_TOKEN_BUDGET`
    (nor below the window, if the window itself is tinier than that floor).
    """
    reserve = int(max_output_tokens) if max_output_tokens else 0

    if explicit_limit and int(explicit_limit) > 0:
        limit = int(explicit_limit)
        window = context_window_for(model) or DEFAULT_CONTEXT_TOKENS
        reserve = _reserve_for(window, reserve)
        return CompactionBudget(limit, reserve, window, "explicit")

    window = context_window_for(model)
    source = "model"
    if window is None:
        window, source = DEFAULT_CONTEXT_TOKENS, "default"

    reserve = _reserve_for(window, reserve)
    margin = min(int(window * CONTEXT_SAFETY_FRACTION), MAX_SAFETY_MARGIN_TOKENS)
    floor = min(MIN_COMPACTION_TOKEN_BUDGET, window)
    limit = max(window - reserve - margin, floor)
    return CompactionBudget(limit, reserve, window, source)


def _reserve_for(window, requested=0):
    """Clamp the output reserve to something sane for ``window``."""
    reserve = int(requested) if requested and int(requested) > 0 else DEFAULT_RESERVED_OUTPUT_TOKENS
    if window <= 0:
        return reserve
    # Never reserve more than half the window: the input needs the other half.
    return max(0, min(reserve, window // 2))


def resolve_compaction_token_limit(model=None, explicit_limit=None, max_output_tokens=None):
    """Just the input-token limit from :func:`compaction_budget`."""
    return compaction_budget(model, explicit_limit, max_output_tokens).token_limit
