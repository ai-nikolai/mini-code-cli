"""Per-request prompt cutting.

The persisted transcript stays intact so history, persistence, compaction and
resume keep working.  Before each model request a lightweight copy is made in
which old tool outputs are reduced to a short head/tail excerpt.  Tool outputs
are the bulk of long-running agent prompts (they are copied into every later
request), while recent outputs are the ones the model is still acting on.

The budget is in estimated tokens, using the same character heuristic as
:mod:`mini_code_cli.tokens`.
"""
from . import media
from . import tokens

DEFAULT_OLD_TOOL_CHARS = 1_200
DEFAULT_RECENT_TOOL_CHARS = 8_000
DEFAULT_KEEP_TOOL_MESSAGES = 4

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


def cut_messages_for_request(messages, max_tokens=0,
                             keep_recent_tool_messages=DEFAULT_KEEP_TOOL_MESSAGES,
                             old_tool_chars=DEFAULT_OLD_TOOL_CHARS,
                             recent_tool_chars=DEFAULT_RECENT_TOOL_CHARS):
    """Return a copy of ``messages`` with old tool outputs clipped.

    The message count and role/tool-call structure are preserved, so the
    transcript remains a valid OpenAI chat request and the caller's persisted
    ``messages`` list is not modified.  ``max_tokens <= 0`` still applies the
    old-tool clipping (the cheap, safe part), but skips the harder budget
    passes.
    """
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
        first_user = next((i for i, m in enumerate(copied)
                           if isinstance(m, dict) and m.get("role") == "user"
                           and not _is_loop_text(m)), None)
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


def _is_loop_text(message):
    text = str(message.get("content") or "")
    return (text.startswith("Current plan for the goal")
            or text.startswith("Recovery plan for the goal")
            or text.startswith("The current goal / latest user instruction")
            or text.startswith("Plan completion summary")
            or text.startswith("Plan verification (")
            or text.startswith("Current plan")
            or text.startswith("Current goal"))
