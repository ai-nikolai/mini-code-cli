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
from urllib.parse import urlsplit, urlunsplit

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

EVENT_LOG_FILENAME = "events.jsonl"
BLOB_DIRNAME = "event_blobs"
EVENT_LOG_VERSION = 1
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_URL_RE = re.compile(r"https?://[^\s\"'<>]+")
_BEARER_RE = re.compile(r"(?i)(Bearer\s+)\S+")
_SECRET_KEY_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")


def _sanitize_url(url):
    """Strip userinfo and query/fragment tokens from an HTTP(S) URL."""
    try:
        parts = urlsplit(str(url))
    except ValueError:
        return "[REDACTED_URL]"
    if not parts.scheme or not parts.netloc:
        return str(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _sensitive_env_values():
    values = []
    for name, value in os.environ.items():
        upper = str(name).upper()
        if any(hint in upper for hint in _SECRET_KEY_HINTS):
            text = str(value or "")
            if len(text) >= 6:
                values.append(text)
    return values


def redact_text(text, secrets=()):
    """Redact active secrets, bearer tokens and URL query/userinfo tokens."""
    out = str(text)
    for secret in sorted(secrets, key=len, reverse=True):
        if secret and len(secret) >= 4:
            out = out.replace(secret, "[REDACTED]")
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _URL_RE.sub(
        lambda match: _sanitize_url(match.group(0).rstrip(").,;]")),
        out)
    return out


def redact_value(value, secrets=()):
    """Recursively redact strings in a JSON-compatible value."""
    if isinstance(value, str):
        if value.startswith(("http://", "https://")) and not any(
                ch.isspace() for ch in value):
            return _sanitize_url(value)
        return redact_text(value, secrets)
    if isinstance(value, dict):
        return {key: redact_value(item, secrets)
                for key, item in value.items()}
    if isinstance(value, list):
        return [redact_value(item, secrets) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item, secrets) for item in value]
    return value


def canonical_json(value):
    """Deterministic JSON used for blob hashing and event lines."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)


def digest_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class EventLog:
    """Thread-safe append-only event writer + content-addressed blob store."""

    def __init__(self, session_dir, secrets=None):
        self.session_dir = os.path.abspath(str(session_dir))
        self.path = os.path.join(self.session_dir, EVENT_LOG_FILENAME)
        self.blob_dir = os.path.join(self.session_dir, BLOB_DIRNAME)
        self._lock = threading.Lock()
        self._seq = self._read_last_seq()
        self._request_counter = 0
        self.last_error = None
        self._secrets = {str(item) for item in (secrets or ()) if item}
        self._secrets.update(_sensitive_env_values())
        try:
            os.makedirs(self.session_dir, exist_ok=True)
            if os.path.isfile(self.path):
                os.chmod(self.path, 0o600)
        except OSError as exc:
            self.last_error = str(exc)
        self._last_size = 0
        try:
            self._last_size = os.path.getsize(self.path)
        except OSError:
            pass

    def add_secret(self, value):
        text = str(value or "")
        if len(text) >= 4:
            self._secrets.add(text)

    def redact(self, value):
        return redact_value(value, self._secrets)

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
        """Store a redacted JSON value; return its SHA-256 hash or None."""
        value = self.redact(value)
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
            return None
        return digest

    def record_message(self, message):
        return self.put_blob(message)

    def record_messages(self, messages):
        return [self.record_message(message) for message in (messages or [])]

    # -- events ------------------------------------------------------------

    def _prepare_append_locked(self):
        try:
            os.makedirs(self.session_dir, exist_ok=True)
            size = (os.path.getsize(self.path)
                    if os.path.isfile(self.path) else 0)
            if size != self._last_size:
                self._seq = self._read_last_seq()
                self._last_size = size
            if size:
                with open(self.path, "rb") as handle:
                    handle.seek(-1, os.SEEK_END)
                    last = handle.read(1)
                if last != b"\n":
                    with open(self.path, "a", encoding="utf-8") as handle:
                        handle.write("\n")
                    size += 1
            self._last_size = size
        except OSError:
            pass

    def emit(self, event_type, **fields):
        with self._lock:
            fields = self.redact(fields)
            lock_handle = None
            try:
                os.makedirs(self.session_dir, exist_ok=True)
                lock_handle = open(self.path + ".lock", "a+")
                if fcntl is not None:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                self._prepare_append_locked()
                self._seq += 1
                event = dict(fields)
                # Reserved metadata is written last and cannot be overridden.
                event.update({
                    "v": EVENT_LOG_VERSION,
                    "seq": self._seq,
                    "ts": time.time(),
                    "type": str(event_type),
                })
                line = canonical_json(event)
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                    handle.flush()
                try:
                    os.chmod(self.path, 0o600)
                except OSError:
                    pass
                try:
                    self._last_size = os.path.getsize(self.path)
                except OSError:
                    pass
                return event
            except OSError as exc:
                self.last_error = str(exc)
                return dict(fields)
            finally:
                if lock_handle is not None:
                    try:
                        if fcntl is not None:
                            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                    lock_handle.close()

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
