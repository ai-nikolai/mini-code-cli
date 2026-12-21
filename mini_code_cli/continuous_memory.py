"""Append-only continuous memory for the ``continuous_memory`` history strategy.

When ``--compaction-strategy continuous_memory`` is active every message is
appended to ``<session-dir>/continuous_memory.jsonl`` with its full original
content (prompt cutting only affects the request copy).  When the active
transcript reaches the context budget, the history is *paged* instead of
summarised: old messages are evicted from the active prompt, a short checkpoint
points at the log, and the model can retrieve exact old entries with the
``memory_search`` / ``memory_read`` / ``memory_tail`` tools.

Nothing in the log is rewritten or deleted, and the rollover does not spend an
LLM call on a summary.
"""
import copy
import functools
import json
import os
import time

from . import media

LOG_FILENAME = "continuous_memory.jsonl"

DEFAULT_SEARCH_LIMIT = 10
MAX_SEARCH_LIMIT = 50
SEARCH_SNIPPET_CHARS = 240

DEFAULT_READ_MAX_CHARS = 8000
MAX_READ_MAX_CHARS = 40000

DEFAULT_TAIL_LIMIT = 5
MAX_TAIL_LIMIT = 20


def checkpoint_message(entry_count=0, last_entry_id=0):
    """Return the deterministic user message that replaces a summary.

    It tells the model exactly what was paged out, how many entries the log
    holds and which read-only tools retrieve them.  The log itself is the
    source of truth; older details are fetched on demand rather than summarised
    away.
    """
    if entry_count:
        where = (f"Entries 1..{entry_count} (latest id #{last_entry_id}) are in "
                 "the append-only continuous-memory log.")
    else:
        where = "Earlier conversation entries are in the append-only continuous-memory log."
    return {
        "role": "user",
        "content": (
            "CONTINUOUS MEMORY CHECKPOINT\n"
            f"{where} Nothing was summarized away. Use memory_search(query) to "
            "find old decisions, commands, outputs or code, memory_read(entry_id, "
            "offset, max_chars) to read a full entry, and memory_tail(limit) for "
            "recent entries. The current plan and in-flight turn are kept below; "
            "retrieve older details only when you need them."
        ),
    }


def _clip(text, limit):
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[:limit] + " [...]"


def message_text(message):
    """Render one stored message as searchable/readable plain text."""
    if not isinstance(message, dict):
        return str(message)
    parts = []
    content = media.content_text(message.get("content") or "")
    if content:
        parts.append(content)
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        parts.append(f"[reasoning]\n{reasoning}")
    for call in message.get("tool_calls") or ():
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        parts.append(
            f"[tool call {call.get('id', '?')}: "
            f"{function.get('name', '?')}("
            f"{function.get('arguments', '')})]")
    return "\n".join(parts)


def _entry_text(entry):
    message = entry.get("message")
    if not isinstance(message, dict):
        return str(entry.get("text") or "")
    return message_text(message)


def _entry_role(entry):
    message = entry.get("message") if isinstance(entry.get("message"), dict) else {}
    role = message.get("role") or entry.get("role") or "?"
    if role == "tool":
        call_id = message.get("tool_call_id") or entry.get("tool_call_id") or ""
        return f"tool {call_id}".strip()
    if role == "assistant" and message.get("tool_calls"):
        names = []
        for call in message.get("tool_calls") or ():
            if isinstance(call, dict):
                names.append((call.get("function") or {}).get("name", "?"))
        if names:
            return "assistant calls " + ",".join(names)
    return str(role)


class MemoryLog:
    """Append-only JSONL log of full session messages with stable ids."""

    def __init__(self, path):
        self.path = path
        self._entries = []
        self._next_id = 1
        self._load()

    def _load(self):
        if not self.path or not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(entry, dict):
                        continue
                    entry_id = entry.get("id")
                    if not isinstance(entry_id, int) or isinstance(entry_id, bool):
                        continue
                    self._entries.append(entry)
                    if entry_id >= self._next_id:
                        self._next_id = entry_id + 1
        except OSError:
            # A damaged/unreadable log degrades to an empty in-memory view;
            # append() will still try to write and report its own error.
            self._entries = []

    @property
    def entries(self):
        return tuple(self._entries)

    def count(self):
        return len(self._entries)

    def last_id(self):
        return self._entries[-1].get("id", 0) if self._entries else 0

    def get(self, entry_id):
        try:
            wanted = int(entry_id)
        except (TypeError, ValueError):
            return None
        for entry in reversed(self._entries):
            if entry.get("id") == wanted:
                return entry
        return None

    def append(self, message, segment=0, message_index=0):
        """Append one message; returns the new entry (raises on write error)."""
        if not isinstance(message, dict):
            raise TypeError("only message dicts can be logged")
        entry_id = self._next_id
        stored = copy.deepcopy(message)
        entry = {
            "id": entry_id,
            "ts": time.time(),
            "segment": int(segment),
            "message_index": int(message_index),
            "role": stored.get("role"),
            "message": stored,
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        self._entries.append(entry)
        self._next_id = entry_id + 1
        return entry

    def search(self, query, limit=DEFAULT_SEARCH_LIMIT):
        terms = [part.lower() for part in str(query or "").split() if part]
        if not terms:
            return []
        results = []
        for entry in reversed(self._entries):
            text = _entry_text(entry)
            lowered = text.lower()
            if not all(term in lowered for term in terms):
                continue
            positions = [lowered.find(term) for term in terms]
            first = min(pos for pos in positions if pos >= 0)
            start = max(0, first - SEARCH_SNIPPET_CHARS // 3)
            end = min(len(text), start + SEARCH_SNIPPET_CHARS)
            snippet = " ".join(text[start:end].split())
            if start > 0:
                snippet = "..." + snippet
            if end < len(text):
                snippet = snippet + "..."
            results.append((entry, snippet))
            if len(results) >= limit:
                break
        return results


def _store_of(store):
    if callable(store):
        store = store()
    return store


def memory_search(query: str, limit: int = DEFAULT_SEARCH_LIMIT, store=None) -> str:
    """Search the session's continuous-memory log for entries containing every query term; returns matching entry ids with short snippets."""
    log = _store_of(store)
    if log is None:
        return "Error: continuous memory is not enabled in this session."
    query = str(query or "").strip()
    if not query:
        return "Error: memory_search needs a non-empty query string."
    try:
        count = max(1, min(int(limit), MAX_SEARCH_LIMIT))
    except (TypeError, ValueError):
        count = DEFAULT_SEARCH_LIMIT
    total = log.count()
    matches = log.search(query, limit=count)
    if not matches:
        if total:
            return (f"No continuous-memory entries matched {query!r} "
                    f"({total} entries, ids 1..{log.last_id()}). Try fewer or "
                    "different terms.")
        return "The continuous-memory log has no entries yet."
    lines = [f"Continuous memory: {len(matches)} match(es) for {query!r} "
             f"out of {total} entries:"]
    for entry, snippet in matches:
        lines.append(f"#{entry.get('id')} [{_entry_role(entry)}] {snippet}")
    lines.append("Use memory_read(entry_id=..., offset=0, max_chars=8000) "
                 "to read a full entry.")
    return "\n".join(lines)


def memory_read(entry_id: int, offset: int = 0, max_chars: int = DEFAULT_READ_MAX_CHARS,
                store=None) -> str:
    """Read one continuous-memory entry in full (or a character range); returns entry metadata and text."""
    log = _store_of(store)
    if log is None:
        return "Error: continuous memory is not enabled in this session."
    try:
        wanted = int(entry_id)
    except (TypeError, ValueError):
        return f"Error: entry_id must be an integer, got {entry_id!r}."
    entry = log.get(wanted)
    if entry is None:
        if log.count():
            return (f"Error: no continuous-memory entry with id {wanted}. "
                    f"Valid ids are 1..{log.last_id()}.")
        return "Error: the continuous-memory log has no entries."
    try:
        start = max(0, int(offset or 0))
    except (TypeError, ValueError):
        start = 0
    try:
        limit = int(max_chars or DEFAULT_READ_MAX_CHARS)
    except (TypeError, ValueError):
        limit = DEFAULT_READ_MAX_CHARS
    limit = max(200, min(limit, MAX_READ_MAX_CHARS))
    body = _entry_text(entry)
    chunk = body[start:start + limit]
    end = start + len(chunk)
    header = (f"Continuous-memory entry #{entry.get('id')} "
              f"[{_entry_role(entry)}] (segment {entry.get('segment', '?')}, "
              f"message {entry.get('message_index', '?')}; "
              f"chars {start}..{end} of {len(body)}):")
    lines = [header, chunk]
    if end < len(body):
        lines.append(
            f"[... truncated: call memory_read(entry_id={entry.get('id')}, "
            f"offset={end}, max_chars={limit}) for more]")
    return "\n".join(lines)


def memory_tail(limit: int = DEFAULT_TAIL_LIMIT, store=None) -> str:
    """Show metadata and short previews of the newest continuous-memory entries."""
    log = _store_of(store)
    if log is None:
        return "Error: continuous memory is not enabled in this session."
    try:
        count = max(1, min(int(limit), MAX_TAIL_LIMIT))
    except (TypeError, ValueError):
        count = DEFAULT_TAIL_LIMIT
    entries = list(log.entries)
    if not entries:
        return "The continuous-memory log has no entries yet."
    shown = entries[-count:]
    lines = [f"Continuous memory: {len(entries)} entries; showing the newest "
             f"{len(shown)}:"]
    for entry in shown:
        text = " ".join(_entry_text(entry).split())
        lines.append(
            f"#{entry.get('id')} [{_entry_role(entry)}] "
            f"({len(_entry_text(entry))} chars) {_clip(text, SEARCH_SNIPPET_CHARS)}")
    lines.append("Use memory_read(entry_id=..., offset=0) for a full entry, or "
                 "memory_search(query=...) to search all entries.")
    return "\n".join(lines)


def memory_functions(store):
    """Tool mapping for the continuous-memory retrieval tools."""
    return {
        "memory_search": functools.partial(memory_search, store=store),
        "memory_read": functools.partial(memory_read, store=store),
        "memory_tail": functools.partial(memory_tail, store=store),
    }
