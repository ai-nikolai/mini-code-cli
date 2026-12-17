"""Append-only session event log and content-addressed blobs.

Every session directory keeps the existing restorable transcript files
(``history_{n}.json``, ``summary_history.json``, ...) plus a sidecar
``events.jsonl`` and ``event_blobs/`` directory. The sidecar records what the
history files cannot:

* session configuration snapshots and mid-session settings changes;
* every LLM request (as immutable message-blob references + tool-schema blob)
  and response (content, reasoning, tool calls, usage, finish reason, errors);
* message provenance (real user/assistant/tool vs loop-injected plan, review,
  verification, nudge, recovery, compaction summary/predictions, image notes);
* tool execution metadata and permission decisions;
* compaction rollovers and resets (with archived segment blobs).

The log is deliberately independent of the history layout so restoring and
navigating sessions is unchanged, and failures to write the sidecar never
interrupt the agent loop. Values are redacted: API keys are never written.

All blobs are canonical JSON hashed with SHA-256; messages are stored once and
referenced by hash from requests, keeping the log small without losing exact
fidelity for training-data export.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
import uuid

EVENT_LOG_FILENAME = "events.jsonl"
BLOB_DIRNAME = "event_blobs"
EVENT_LOG_VERSION = 1
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_json(value):
    """Deterministic JSON used for blob hashing and event lines."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)


def digest_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class EventLog:
    """Thread-safe append-only event writer + content-addressed blob store."""

    def __init__(self, session_dir):
        self.session_dir = os.path.abspath(str(session_dir))
        self.path = os.path.join(self.session_dir, EVENT_LOG_FILENAME)
        self.blob_dir = os.path.join(self.session_dir, BLOB_DIRNAME)
        self._lock = threading.Lock()
        self._seq = self._read_last_seq()
        self._request_counter = 0
        self.last_error = None
        try:
            os.makedirs(self.session_dir, exist_ok=True)
        except OSError as exc:
            self.last_error = str(exc)

    def _read_last_seq(self):
        last = 0
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(event, dict):
                        try:
                            last = max(last, int(event.get("seq", 0)))
                        except (TypeError, ValueError):
                            pass
        except OSError:
            pass
        return last

    # -- blobs -------------------------------------------------------------

    def put_blob(self, value):
        """Store ``value`` as JSON, returning its SHA-256 content hash."""
        digest = digest_json(value)
        path = os.path.join(self.blob_dir, digest + ".json")
        if os.path.isfile(path):
            return digest
        try:
            os.makedirs(self.blob_dir, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".blob-", suffix=".json",
                                       dir=self.blob_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(canonical_json(value))
                try:
                    os.chmod(tmp, 0o600)
                except OSError:
                    pass
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError as exc:
            self.last_error = str(exc)
        return digest

    def record_message(self, message):
        return self.put_blob(message)

    def record_messages(self, messages):
        return [self.record_message(message) for message in (messages or [])]

    # -- events ------------------------------------------------------------

    def emit(self, event_type, **fields):
        with self._lock:
            self._seq += 1
            event = {
                "v": EVENT_LOG_VERSION,
                "seq": self._seq,
                "ts": time.time(),
                "type": str(event_type),
            }
            event.update(fields)
            line = canonical_json(event)
            try:
                os.makedirs(self.session_dir, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                    handle.flush()
            except OSError as exc:
                self.last_error = str(exc)
            return event

    # -- LLM exchange convenience -----------------------------------------

    def log_llm_request(self, purpose, messages, *, model=None,
                        server_url=None, temperature=None, max_tokens=None,
                        timeout=None, tools=None, segment=None, extra=None):
        with self._lock:
            self._request_counter += 1
            request_id = f"req-{self._request_counter}-{uuid.uuid4().hex[:8]}"
        message_hashes = self.record_messages(messages)
        tools_sha = None
        tool_names = []
        if tools is not None:
            tools_sha = self.put_blob(tools)
            tool_names = [
                ((tool or {}).get("function") or {}).get("name")
                for tool in tools
                if isinstance(tool, dict)
            ]
        fields = {
            "request_id": request_id,
            "purpose": str(purpose),
            "model": model,
            "server_url": server_url,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "message_count": len(message_hashes),
            "message_hashes": message_hashes,
            "tools_sha256": tools_sha,
            "tool_names": [name for name in tool_names if name],
            "segment": segment,
        }
        if extra:
            fields["extra"] = extra
        self.emit("llm_request", **fields)
        return request_id

    def log_llm_response(self, request_id, purpose, *, content=None,
                         tool_calls=None, usage=None, reasoning_content=None,
                         ok=True, error=None, duration_ms=None,
                         finish_reason=None, extra=None):
        usage = dict(usage or {})
        if finish_reason is None:
            finish_reason = usage.get("finish_reason")
        fields = {
            "request_id": request_id,
            "purpose": str(purpose),
            "ok": bool(ok),
            "finish_reason": finish_reason,
            "usage": usage,
            "content": "" if content is None else str(content),
            "tool_calls": list(tool_calls or []),
            "reasoning_content": reasoning_content,
            "error": error,
            "duration_ms": (round(float(duration_ms), 1)
                            if duration_ms is not None else None),
        }
        if extra:
            fields["extra"] = extra
        self.emit("llm_response", **fields)


# ---------------------------------------------------------------------------
# readers (used by the training exporter and tests)
# ---------------------------------------------------------------------------

def load_events(session_dir):
    """Read all valid event objects from ``events.jsonl`` (tolerant)."""
    path = os.path.join(os.path.abspath(str(session_dir)),
                        EVENT_LOG_FILENAME)
    events = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(event, dict):
                    events.append(event)
    except OSError:
        pass
    events.sort(key=lambda event: (event.get("seq", 0), event.get("ts", 0)))
    return events


def has_event_log(session_dir):
    return os.path.isfile(os.path.join(os.path.abspath(str(session_dir)),
                                       EVENT_LOG_FILENAME))


def blob_path(session_dir, digest):
    if not isinstance(digest, str) or not _SHA_RE.match(digest):
        return None
    return os.path.join(os.path.abspath(str(session_dir)), BLOB_DIRNAME,
                        digest + ".json")


def load_blob(session_dir, digest):
    path = blob_path(session_dir, digest)
    if path is None:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError, TypeError):
        return None


def load_request_messages(session_dir, request_event):
    messages = []
    for digest in request_event.get("message_hashes") or []:
        message = load_blob(session_dir, digest)
        if message is not None:
            messages.append(message)
    return messages
