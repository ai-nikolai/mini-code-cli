"""mini_code_cli.tokens — cheap token estimation for the compaction decision.

Compaction has to decide *before* the next request whether the conversation will
still fit in the model's context window. Getting that number exactly right needs
the model's tokenizer, which we do not have; a local vLLM/SGLang server reports
``prompt_tokens`` only *after* a call, i.e. one round-trip too late to prevent an
overflow.

So two things are combined:

  * :func:`estimate_messages_tokens` -- a dependency-free heuristic (roughly four
    characters per token, plus a small per-message overhead for the role markers
    and chat-format boilerplate).
  * :func:`project_input_tokens` -- the server's own reported ``prompt_tokens``
    for the transcript it has already seen, plus the heuristic for whatever has
    been appended since (a tool result, an assistant reply, the injected plan).

The heuristic deliberately errs on the *high* side: compacting a little early
costs one summary call, whereas compacting too late costs a failed request in
the middle of a turn. Note the one known under-estimate -- tool schemas sent with
every request are not counted -- which is why the budget resolver keeps a
percentage of the window as slack (see :mod:`mini_code_cli.config`).
"""
import json
import math

from . import media

# Roughly how many characters of text one token covers. English prose and code
# both sit near 4; JSON tool output is a little denser, so this is a slight
# over-estimate for those, which is the safe direction.
CHARS_PER_TOKEN = 4

# Per-message boilerplate: the role marker, the separators, and the tokens the
# chat template spends turning one message into the next.
MESSAGE_OVERHEAD_TOKENS = 4

# The "assistant has begun replying" suffix a chat template appends to prime the
# next completion. Counted once per request, not per message.
REPLY_PRIMING_TOKENS = 3


def estimate_text_tokens(text):
    """Estimate the tokens in a plain string (0 for empty/None)."""
    if not text:
        return 0
    return math.ceil(len(str(text)) / CHARS_PER_TOKEN)


def estimate_message_tokens(message):
    """Estimate the tokens one chat message contributes to a request.

    Counts the content, the JSON of any ``tool_calls`` (a tool call's arguments
    can be far larger than its content), any thinking-mode ``reasoning_content``
    (which the server concatenates back into the context on requests that carry
    ``tools``, so it really is prompt weight) and the name / tool-call-id
    fields, plus the fixed per-message overhead. Any non-dict input counts as 0.
    """
    if not isinstance(message, dict):
        return 0

    total = MESSAGE_OVERHEAD_TOKENS
    content = message.get("content")
    total += estimate_text_tokens(media.content_text(content))
    refs = media.image_refs(content)
    total += len(refs) * media.IMAGE_TOKEN_ESTIMATE
    # A thinking-mode turn keeps its chain of thought on the assistant message
    # and re-sends it (see utils.call_openai_server), so it occupies prompt
    # space in every later request that carries tools.
    total += estimate_text_tokens(message.get("reasoning_content"))

    tool_calls = message.get("tool_calls")
    if tool_calls:
        try:
            total += estimate_text_tokens(json.dumps(tool_calls, default=str))
        except (TypeError, ValueError):
            # Something pathological in the payload: count it by repr instead of
            # raising, because a bad estimate must never break the loop.
            total += estimate_text_tokens(repr(tool_calls))

    for key in ("name", "tool_call_id"):
        value = message.get(key)
        if value:
            total += estimate_text_tokens(value)

    return total


def estimate_messages_tokens(messages):
    """Estimate the prompt tokens for a whole message list.

    Returns 0 for an empty/None transcript; otherwise the sum of the per-message
    estimates plus the one-off reply priming of the request.
    """
    if not messages:
        return 0
    return sum(estimate_message_tokens(m) for m in messages) + REPLY_PRIMING_TOKENS


#: The fixed categories ``/context`` reports, in display order. Values are
#: token estimates; the keys stay stable so the command and its tests share one
#: name. Tool outputs are reported separately per tool under
#: ``"tool output: <tool-name>"`` keys (inserted after these fixed categories).
CONTEXT_CATEGORIES = (
    "system prompt",
    "skill.md files",
    "user messages",
    "assistant messages",
    "tool calls",
    "reasoning",
    "request overhead",
    "other messages",
)


def _tool_calls_tokens(tool_calls):
    """Estimate the JSON argument payload of an assistant tool-call turn."""
    if not tool_calls:
        return 0
    try:
        return estimate_text_tokens(json.dumps(tool_calls, default=str))
    except (TypeError, ValueError):
        return estimate_text_tokens(repr(tool_calls))


def _tool_call_details(messages):
    """Map tool-call ids to ``(tool_name, arguments_text)`` for tool results."""
    details = {}
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            call_id = str(call.get("id") or "").strip()
            if not call_id:
                continue
            function = call.get("function") or {}
            if not isinstance(function, dict):
                function = {}
            name = str(function.get("name") or "").strip() or "unknown"
            arguments = function.get("arguments", "")
            if not isinstance(arguments, str):
                try:
                    arguments = json.dumps(arguments, default=str)
                except (TypeError, ValueError):
                    arguments = repr(arguments)
            details[call_id] = (name, arguments)
    return details


def _is_skill_read(tool_name, arguments):
    """True when a tool result is the contents of a skill.md/SKILLS.md file."""
    name = str(tool_name or "")
    if name == "read_skill":
        return True
    text = str(arguments or "")
    parsed = {}
    try:
        loaded = json.loads(text) if text.strip() else {}
        if isinstance(loaded, dict):
            parsed = loaded
    except (TypeError, ValueError):
        parsed = {}
    path = str(parsed.get("file_path") or parsed.get("path") or "")
    if not path:
        lower = text.lower()
    else:
        lower = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()
    is_skill_file = lower in ("skill.md", "skills.md")
    if name == "read_skill_file":
        return is_skill_file
    if name == "read_file":
        return is_skill_file
    return False


def context_breakdown(messages):
    """Estimate how the current transcript fills the context, by category.

    The values add up exactly to :func:`estimate_messages_tokens` for the same
    list, so ``/context`` can show a split that agrees with the context bar. The
    assistant's content, tool-call arguments and thinking-mode reasoning are
    separated because they are very different kinds of context weight; skill.md
    file contents loaded via the skill tools get their own row, and tool outputs
    are split per tool under ``"tool output: <tool-name>"`` keys.

    Returns an ordered ``{category: tokens}`` mapping. This is an estimate like
    every number in this module: no tokenizer is available before the request.
    """
    categories = {name: 0 for name in CONTEXT_CATEGORIES}
    tool_calls = _tool_call_details(messages)
    tool_outputs = {}
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "system":
            categories["system prompt"] += estimate_message_tokens(message)
        elif role == "user":
            categories["user messages"] += estimate_message_tokens(message)
        elif role == "assistant":
            categories["assistant messages"] += estimate_message_tokens(message)
            categories["tool calls"] += _tool_calls_tokens(
                message.get("tool_calls"))
            categories["reasoning"] += estimate_text_tokens(
                message.get("reasoning_content"))
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or "").strip()
            tool_name, arguments = tool_calls.get(call_id, ("unknown", ""))
            tokens = estimate_message_tokens(message)
            if _is_skill_read(tool_name, arguments):
                categories["skill.md files"] += tokens
            else:
                key = f"tool output: {tool_name}"
                tool_outputs[key] = tool_outputs.get(key, 0) + tokens
        else:
            categories["other messages"] += estimate_message_tokens(message)

    # The assistant row above includes the tool-call JSON and reasoning; move
    # those into their own rows so the assistant row is its visible content.
    categories["assistant messages"] -= (
        categories["tool calls"] + categories["reasoning"])
    if messages:
        categories["request overhead"] += REPLY_PRIMING_TOKENS
    for key in sorted(tool_outputs, key=lambda item: (-tool_outputs[item], item)):
        categories[key] = tool_outputs[key]
    return categories


def reconciled_context_breakdown(messages, projected_tokens=0):
    """Return ``(breakdown, total)`` reconciled with the context projection.

    ``/context`` and the headless protocol share this helper so their breakdown
    rows agree with the context bar. Any extra estimated by the projection (for
    example tool schemas added server-side) lands in the request-overhead row.
    """
    breakdown = context_breakdown(messages)
    estimated = sum(breakdown.values())
    try:
        projected = max(int(projected_tokens or 0), 0)
    except (TypeError, ValueError):
        projected = 0
    total = max(estimated, projected)
    if total > estimated:
        breakdown["request overhead"] += total - estimated
    return breakdown, total


def project_input_tokens(messages, reported_prompt_tokens=0, reported_message_count=0):
    """Estimate the input size of the *next* request for ``messages``.

    ``reported_prompt_tokens`` is what the server said the last request cost, and
    ``reported_message_count`` is how many messages that request actually
    contained (both come from the previous LLM call, see
    ``AgentSession._note_prompt_size``). Because the server's count is exact for
    the prefix it covered, it is used as-is and only the messages appended since
    are estimated on top -- which is what keeps the projection accurate as a turn
    grows, instead of only right after a reply.

    Falls back to a plain :func:`estimate_messages_tokens` when there is no
    usable report (no call yet, a server that reports nothing, or a transcript
    that has *shrunk* since -- the last case being a compaction or a ``/reset``,
    where the old report describes a conversation that no longer exists).
    """
    messages = messages or []
    reported = max(int(reported_prompt_tokens or 0), 0)
    seen = max(int(reported_message_count or 0), 0)

    if reported <= 0 or seen <= 0 or seen > len(messages):
        return estimate_messages_tokens(messages)

    return reported + estimate_messages_tokens(messages[seen:])
