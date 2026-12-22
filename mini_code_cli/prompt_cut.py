"""Per-request prompt cutting, designed to preserve vLLM prefix cache hits.

The persisted transcript stays intact so history, persistence, compaction and
resume keep working. Before each model request a lightweight copy is made in
which large content is reduced.

Two modes are available:

* ``stable`` (default) -- every message gets its final clipped form the first
  time it is sent and is never rewritten by later requests. Later requests are
  append-only extensions of the cached prompt, so vLLM can reuse the whole
  prefix up to the newest message. If the budget is exceeded, only the new,
  not-yet-cached tail is clipped first. Only if the frozen prefix itself is over
  budget does a one-time "hard reset" compress old tool outputs; that happens
  rarely (amortised) instead of re-clipping a boundary message every turn.
* ``sliding`` -- the original age-based behaviour: the newest few tool outputs
  use a generous cap and older ones are re-clipped to a smaller cap. This may
  keep more recent detail, but each time a tool output crosses the boundary its
  tokens change, invalidating the prefix cache from that message to the end of
  the prompt on every turn.

The budget is in estimated tokens, using the same character heuristic as
:mod:`mini_code_cli.tokens`.
"""
from . import media
from . import tokens

DEFAULT_OLD_TOOL_CHARS = 1_200
DEFAULT_RECENT_TOOL_CHARS = 8_000
DEFAULT_KEEP_TOOL_MESSAGES = 4
DEFAULT_CUT_MODE = "stable"
CUT_MODES = ("stable", "sliding")

_CUT_MARKER = "\n[... older tool output clipped to save prompt tokens; re-run the tool if you need it ...]\n"
_OMITTED = "[older tool output omitted to save prompt tokens; re-run the tool if needed]"


def clip_text(text, limit):
    """Keep the beginning and end of a long string within ``limit`` chars."""
    text = media.content_text(text)
    limit = int(limit)
    if limit <= 0:
        return text[:0]
    if len(text) <= limit:
        return text
    marker = _CUT_MARKER
    if len(marker) >= limit:
        return text[:limit]
    half = max(0, (limit - len(marker)) // 2)
    return text[:half] + marker + text[-(limit - len(marker) - half):]


def _copy_messages(messages):
    copied = []
    for message in messages or ():
        if isinstance(message, dict):
            item = dict(message)
            content = item.get("content")
            if isinstance(content, str):
                item["content"] = content
            copied.append(item)
        else:
            copied.append(message)
    return copied


def _tool_indices(messages):
    return [index for index, message in enumerate(messages)
            if isinstance(message, dict) and message.get("role") == "tool"]


def _clip_tools(messages, recent, old_chars, recent_chars):
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        limit = recent_chars if index in recent else old_chars
        message["content"] = clip_text(content, limit)


def _is_loop_text(message):
    text = str(message.get("content") or "")
    return (text.startswith("Current plan for the goal")
            or text.startswith("Recovery plan for the goal")
            or text.startswith("The current goal / latest user instruction")
            or text.startswith("Plan completion summary")
            or text.startswith("Plan verification (")
            or text.startswith("Here is a summary of our earlier conversation")
            or text.startswith("CONTINUOUS MEMORY CHECKPOINT")
            or text.startswith("Image read from the task")
            or text.startswith("This is a continuation nudge")
            or text.startswith("Current plan")
            or text.startswith("Current goal"))


def _first_user_index(messages):
    return next((i for i, m in enumerate(messages)
                 if isinstance(m, dict) and m.get("role") == "user"
                 and not _is_loop_text(m)), None)


def _cut_sliding(messages, max_tokens, keep_recent_tool_messages,
                 old_tool_chars, recent_tool_chars):
    copied = _copy_messages(messages)
    tool_indices = _tool_indices(copied)
    keep = max(0, int(keep_recent_tool_messages))
    recent = set(tool_indices[-keep:]) if keep else set()
    old_chars = max(0, int(old_tool_chars))
    recent_chars = max(0, int(recent_tool_chars))
    _clip_tools(copied, recent, old_chars, recent_chars)

    if max_tokens and max_tokens > 0 and tokens.estimate_messages_tokens(copied) > max_tokens:
        # Stage 2: keep only a tiny stub for old tool outputs and a smaller
        # recent excerpt.
        _clip_tools(copied, recent, 240, min(recent_chars, 4_000))
    if max_tokens and max_tokens > 0 and tokens.estimate_messages_tokens(copied) > max_tokens:
        # Stage 3: old tool outputs become one line; recent stay capped.
        for index in tool_indices:
            if index in recent:
                continue
            message = copied[index]
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                message["content"] = _OMITTED
    if max_tokens and max_tokens > 0 and tokens.estimate_messages_tokens(copied) > max_tokens:
        # Stage 4: clip large old non-tool content too, protecting the system
        # prompt, the initial request, the newest messages and loop-injected
        # goal/plan blocks.
        protected = set(range(max(0, len(copied) - 6), len(copied)))
        first_user = _first_user_index(copied)
        if first_user is not None:
            protected.add(first_user)
        for index, message in enumerate(copied):
            if index in protected or not isinstance(message, dict):
                continue
            if message.get("role") == "system" or message.get("role") == "tool":
                continue
            content = message.get("content")
            if not isinstance(content, str) or len(content) <= 2_000:
                continue
            if _is_loop_text(message):
                continue
            message["content"] = clip_text(content, 2_000)
    return copied


def _cut_stable(messages, max_tokens, keep_recent_tool_messages,
                old_tool_chars, state):
    """Append-only cutting; see module docstring.

    ``state`` (optional dict) maps ``id(original_message)`` to the exact content
    sent for it on an earlier request. It both freezes that content and lets a
    budget hard reset remember its result; AgentSession keeps one per session.
    Without a state dict the transformation is still deterministic for a fixed
    transcript, which is enough for tests and stateless callers.
    """
    source = list(messages or ())
    copied = []
    new_indices = []
    live_state = {}
    fixed_tool_chars = max(0, int(old_tool_chars))

    for index, message in enumerate(source):
        if not isinstance(message, dict):
            copied.append(message)
            continue
        item = dict(message)
        content = item.get("content")
        if isinstance(content, str):
            key = id(message)
            if state is not None and key in state:
                item["content"] = state[key]
                live_state[key] = item["content"]
            else:
                if message.get("role") == "tool":
                    item["content"] = clip_text(content, fixed_tool_chars)
                new_indices.append(index)
                if state is not None:
                    live_state[key] = item["content"]
        copied.append(item)

    if (max_tokens and max_tokens > 0
            and tokens.estimate_messages_tokens(copied) > max_tokens):
        _fit_stable_budget(copied, source, new_indices, max_tokens,
                           keep_recent_tool_messages, state, live_state)

    if state is not None:
        state.clear()
        state.update(live_state)
    return copied


def _set_message_content(copied, source, index, text, state, live_state):
    message = copied[index]
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        return
    message["content"] = text
    original = source[index] if index < len(source) else None
    if state is not None and isinstance(original, dict):
        live_state[id(original)] = text


def _fit_stable_budget(copied, source, new_indices, max_tokens,
                       keep_recent_tool_messages, state, live_state):
    def over_budget():
        return tokens.estimate_messages_tokens(copied) > max_tokens

    # Phase 1: these messages were appended after the last request, so their
    # tokens are not in the cached prefix yet. Clipping them costs no cache hit.
    for index in reversed(new_indices):
        if not over_budget():
            return
        message = copied[index]
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if message.get("role") == "tool" and len(content) > 240:
            _set_message_content(copied, source, index,
                                 clip_text(content, 240), state, live_state)
    first_user = _first_user_index(copied)
    for index in new_indices:
        if not over_budget():
            return
        if index == first_user:
            continue
        message = copied[index]
        if not isinstance(message, dict) or message.get("role") in ("system", "tool"):
            continue
        if _is_loop_text(message):
            continue
        content = message.get("content")
        if isinstance(content, str) and len(content) > 2_000:
            _set_message_content(copied, source, index,
                                 clip_text(content, 2_000), state, live_state)

    # Phase 2: the frozen prefix itself is over budget. Do a one-time hard
    # reset instead of moving a clipping boundary every turn: stub old tool
    # outputs from newest to oldest (preserving the longest possible cached
    # prefix for the tokens freed), keeping the newest few intact first.
    tool_indices = _tool_indices(copied)
    keep = max(0, int(keep_recent_tool_messages))
    protected_tools = set(tool_indices[-keep:]) if keep else set()
    for index in reversed(tool_indices):
        if not over_budget():
            break
        if index in protected_tools:
            continue
        content = copied[index].get("content")
        if isinstance(content, str) and len(content) > len(_OMITTED):
            _set_message_content(copied, source, index, _OMITTED,
                                 state, live_state)

    # Large old non-tool messages (assistant prose, injected summaries): clip
    # newest first, protecting system, initial user and loop goal/plan blocks.
    if over_budget():
        for index in range(len(copied) - 1, -1, -1):
            if not over_budget():
                break
            message = copied[index]
            if not isinstance(message, dict):
                continue
            if index == first_user or message.get("role") == "system":
                continue
            if message.get("role") == "tool" or _is_loop_text(message):
                continue
            content = message.get("content")
            if isinstance(content, str) and len(content) > 2_000:
                _set_message_content(copied, source, index,
                                     clip_text(content, 2_000), state, live_state)

    # Last resort: shorten the most recent tool outputs as well (a single
    # one-time reset when the preserved tail cannot fit).
    if over_budget():
        for index in reversed(tool_indices):
            if not over_budget():
                break
            content = copied[index].get("content")
            if isinstance(content, str) and len(content) > 240:
                _set_message_content(copied, source, index,
                                     clip_text(content, 240), state, live_state)


def cut_messages_for_request(messages, max_tokens=0,
                             keep_recent_tool_messages=DEFAULT_KEEP_TOOL_MESSAGES,
                             old_tool_chars=DEFAULT_OLD_TOOL_CHARS,
                             recent_tool_chars=DEFAULT_RECENT_TOOL_CHARS,
                             stable=True, state=None):
    """Return a copy of ``messages`` with old/large tool outputs clipped.

    The message count and role/tool-call structure are preserved, so the
    transcript remains a valid OpenAI chat request and the caller's persisted
    ``messages`` list is not modified. In ``stable`` mode pass the same ``state``
    dict across requests to freeze each message's sent content.
    """
    if stable:
        return _cut_stable(messages, max_tokens, keep_recent_tool_messages,
                           old_tool_chars, state)
    return _cut_sliding(messages, max_tokens, keep_recent_tool_messages,
                        old_tool_chars, recent_tool_chars)
