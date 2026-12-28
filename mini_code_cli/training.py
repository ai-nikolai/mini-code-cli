"""Build clean fine-tuning JSONL from a mini-code session.

Two modes:

* **exact** (needs ``events.jsonl``) — one example per logged LLM call built
  from the exact immutable request messages/tools and the recorded response.
  This is the cleanest source: it already accounts for mid-session settings
  changes, compaction and loop-injected prompts (tagged in metadata).
* **transcript** — reconstructs the conversation from ``history_{n}.json``
  segments, skipping loop-injected / compaction-synthetic messages and
  de-duplicating the in-flight tail kept across a compaction rollover. Works
  for legacy sessions too, with prefix-heuristic provenance.

Usage as a library::

    from mini_code_cli import training
    summary = training.export_session(session_dir, "train.jsonl")

Or from the CLI::

    mini-code --export-training <session-dir-or-id> --export-out train.jsonl
"""
from __future__ import annotations

import json
import os
import sys

from . import event_log
from . import media
from . import persistence

#: Prompt/synthetic sources excluded from reconstructed transcripts by default.
SYNTHETIC_SOURCES = frozenset({
    "system", "plan", "plan_review", "plan_verify", "nudge", "recovery",
    "compaction_summary", "compaction_checkpoint",
    "compaction_predicted_files",
    "compaction_predicted_messages", "compaction_extra", "image_note",
    "agent_md", "preserved", "kept_tail", "loop_injected",
})

#: Prefixes used for legacy sessions without event-log provenance (kept in sync
#: with agent_loop._LOOP_INJECTED_USER_PREFIXES + compaction summary).
_LEGACY_PREFIXES = (
    "Current plan for the goal (from CURRENT_PLAN.md):",
    "Recovery plan for the goal:",
    "Plan completion summary (from CURRENT_PLAN.md):",
    "Plan verification (from CURRENT_PLAN.md):",
    "Plan verification (open-plan):",
    "Image read from the task:",
    "Here is a summary of our earlier conversation so far:",
    "The current goal / latest user instruction (from CURRENT_GOAL.md):",
    "Your open-plan document (from .mini/PLAN.md):",
    "This is a continuation nudge",
    "CONTINUOUS MEMORY CHECKPOINT",
)


def _fallback_source(message):
    role = (message or {}).get("role")
    if role == "system":
        return "system"
    if role == "assistant":
        return "assistant"
    if role == "tool":
        return "tool"
    if role == "user":
        text = media.content_text(message.get("content")).lstrip()
        if text.startswith("Here is a summary of our earlier conversation so far:"):
            return "compaction_summary"
        if text.startswith("Current plan for the goal"):
            return "plan"
        if text.startswith("Recovery plan for the goal"):
            return "plan"
        if text.startswith("Plan completion summary"):
            return "plan_review"
        if text.startswith("Plan verification"):
            return "plan_verify"
        if text.startswith("Image read from the task"):
            return "image_note"
        if text.startswith("CONTINUOUS MEMORY CHECKPOINT"):
            return "compaction_checkpoint"
        if any(text.startswith(prefix) for prefix in _LEGACY_PREFIXES):
            return "loop_injected"
        return "user"
    return role or "unknown"


def _load_segment(directory, index):
    path = os.path.join(directory, f"history_{int(index)}.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, list):
        return None
    return [m for m in data if isinstance(m, dict)]


def _provenance_from_events(events):
    """Map ``(segment, index) -> source`` and message hashes -> sources."""
    by_position = {}
    by_hash = {}
    request_for_hash = {}
    for event in events:
        etype = event.get("type")
        if etype == "message":
            try:
                segment = int(event.get("segment", 0))
                index = int(event.get("index", 0))
            except (TypeError, ValueError):
                continue
            source = str(event.get("source") or "unknown")
            by_position[(segment, index)] = source
            digest = event.get("message_sha256")
            if digest:
                by_hash.setdefault(digest, set()).add(source)
                if event.get("request_id"):
                    request_for_hash[digest] = event.get("request_id")
        elif etype == "compaction":
            try:
                new_segment = int(event.get("new_segment", 0))
            except (TypeError, ValueError):
                continue
            hashes = event.get("message_hashes") or []
            sources = event.get("message_sources") or []
            for i, source in enumerate(sources):
                by_position[(new_segment, i)] = str(source)
                if i < len(hashes):
                    by_hash.setdefault(hashes[i], set()).add(str(source))
    return by_position, by_hash, request_for_hash


def _strip_leading_overlap(previous_messages, new_messages):
    """Remove messages at the start of ``new_messages`` duplicating the suffix
    of ``previous_messages`` (the in-flight tail kept across compaction)."""
    if not previous_messages or not new_messages:
        return new_messages
    prev_hashes = [event_log.digest_json(m) for m in previous_messages]
    new_hashes = [event_log.digest_json(m) for m in new_messages]
    limit = min(len(prev_hashes), len(new_hashes))
    for size in range(limit, 0, -1):
        if prev_hashes[-size:] == new_hashes[:size]:
            return new_messages[size:]
    return new_messages


# ---------------------------------------------------------------------------
# exact-request export
# ---------------------------------------------------------------------------

def export_exact(session_dir, *, include_aux=False, include_failed=False,
                 exclude_compacted=False, include_reasoning=True,
                 materialize_images=False, stats=None):
    session_dir = os.path.abspath(str(session_dir))
    session_id = os.path.basename(session_dir.rstrip(os.sep))
    if stats is None:
        stats = {}
    stats.setdefault("skipped_missing_blobs", 0)
    stats.setdefault("skipped_missing_responses", 0)
    events = event_log.load_events(session_dir)
    _, by_hash, _ = _provenance_from_events(events)
    requests = []
    responses = {}
    for event in events:
        if event.get("type") == "llm_request":
            requests.append(event)
        elif event.get("type") == "llm_response":
            request_id = event.get("request_id")
            if request_id:
                responses.setdefault(request_id, []).append(event)
    records = []
    for request in requests:
        request_id = request.get("request_id")
        if not request_id:
            continue
        purpose = request.get("purpose") or "main"
        if not include_aux and purpose != "main":
            continue
        response_list = responses.get(request_id) or []
        if not response_list:
            stats["skipped_missing_responses"] += 1
            continue
        response = response_list.pop(0)
        if not include_failed:
            if not response.get("ok", True):
                continue
            if response.get("finish_reason") == "length":
                continue
            if (not response.get("content")
                    and not response.get("tool_calls")):
                continue
        messages = event_log.load_request_messages(session_dir, request)
        if len(messages) != int(request.get("message_count", len(messages))):
            stats["skipped_missing_blobs"] += 1
            continue
        if not include_reasoning:
            cleaned_messages = []
            for item in messages:
                if isinstance(item, dict):
                    item = dict(item)
                    item.pop("reasoning_content", None)
                cleaned_messages.append(item)
            messages = cleaned_messages
        hashes = request.get("message_hashes") or []
        synthetic = set()
        for digest in hashes:
            synthetic.update(by_hash.get(digest, ()))
        # Prompt cutting sends clipped copies whose content hashes differ from
        # the original message events, so exact-request provenance also falls
        # back to the loop-prefix classifier for anything in this request.
        for item in messages:
            if isinstance(item, dict):
                synthetic.add(_fallback_source(item))
        synthetic = sorted(source for source in synthetic
                           if source in SYNTHETIC_SOURCES
                           or source.startswith("compaction_"))
        segment = request.get("segment")
        context_compacted = bool(
            (isinstance(segment, int) and segment > 0)
            or any(source.startswith("compaction_") for source in synthetic))
        if exclude_compacted and context_compacted:
            continue
        tools = (event_log.load_blob(session_dir, request["tools_sha256"])
                 if request.get("tools_sha256") else None)
        if materialize_images:
            messages = media.materialize_messages(messages)
        completion = {"role": "assistant",
                      "content": response.get("content") or ""}
        if response.get("tool_calls"):
            completion["tool_calls"] = response["tool_calls"]
        if include_reasoning and response.get("reasoning_content") is not None:
            completion["reasoning_content"] = response["reasoning_content"]
        record = {
            "id": f"{session_id}:{request_id}",
            "messages": list(messages) + [completion],
            "metadata": {
                "mode": "exact_request",
                "session_id": session_id,
                "request_id": request_id,
                "purpose": purpose,
                "model": request.get("model"),
                "server_url": request.get("server_url"),
                "temperature": request.get("temperature"),
                "max_tokens": request.get("max_tokens"),
                "timeout": request.get("timeout"),
                "segment": segment,
                "context_compacted": context_compacted,
                "synthetic_sources": synthetic,
                "finish_reason": response.get("finish_reason"),
                "usage": response.get("usage") or {},
                "ok": bool(response.get("ok", True)),
                "error": response.get("error"),
                "duration_ms": response.get("duration_ms"),
                "tool_names": request.get("tool_names") or [],
                "timestamp": response.get("ts"),
            },
        }
        if isinstance(tools, list) and tools:
            record["tools"] = tools
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# reconstructed-transcript export
# ---------------------------------------------------------------------------

def export_transcript(session_dir, *, include_reasoning=True,
                      include_aux=False, include_failed=False,
                      exclude_compacted=False, materialize_images=False,
                      stats=None):
    if stats is None:
        stats = {}
    stats.setdefault("skipped_missing_blobs", 0)
    session_dir = os.path.abspath(str(session_dir))
    session_id = os.path.basename(session_dir.rstrip(os.sep))
    events = event_log.load_events(session_dir)
    by_position, _, request_for_hash = _provenance_from_events(events)
    requests = {ev.get("request_id"): ev for ev in events
                if ev.get("type") == "llm_request" and ev.get("request_id")}
    compaction_segments = {
        ev.get("new_segment") for ev in events
        if ev.get("type") == "compaction"
        and isinstance(ev.get("new_segment"), int)
    }
    segments = persistence.history_segment_indices(session_dir)
    if not segments:
        segments = [0] if os.path.isfile(
            os.path.join(session_dir, "history_0.json")) else []

    cleaned = []  # list of (message, source, segment_index)
    for segment_index in segments:
        raw = _load_segment(session_dir, segment_index)
        if raw is None:
            continue
        segment_messages = []
        for index, message in enumerate(raw):
            source = (by_position.get((segment_index, index))
                      or _fallback_source(message))
            if message.get("role") == "system":
                if segment_index == 0 and not cleaned:
                    segment_messages.append((message, "system"))
                continue
            if source in SYNTHETIC_SOURCES:
                continue
            segment_messages.append((message, source))
        if segment_index > 0 and segment_index not in compaction_segments:
            previous = [item[0] for item in cleaned]
            just_messages = [item[0] for item in segment_messages]
            trimmed = _strip_leading_overlap(previous, just_messages)
            segment_messages = segment_messages[len(just_messages) - len(trimmed):]
        for message, source in segment_messages:
            cleaned.append((message, source, segment_index))

    records = []
    conversation = []
    for message, source, segment_index in cleaned:
        if message.get("role") == "system":
            conversation.append(dict(message))
            continue
        conversation.append(dict(message))
        if message.get("role") != "assistant":
            continue
        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []
        if not content and not tool_calls and not include_failed:
            continue
        if not include_aux and source != "assistant":
            continue
        digest = event_log.digest_json(message)
        request_id = request_for_hash.get(digest)
        request = requests.get(request_id) if request_id else None
        if exclude_compacted and request and isinstance(
                request.get("segment"), int) and request["segment"] > 0:
            continue
        tools = (event_log.load_blob(session_dir, request["tools_sha256"])
                 if request and request.get("tools_sha256") else None)
        messages = [dict(m) for m in conversation]
        if not include_reasoning:
            for item in messages:
                item.pop("reasoning_content", None)
        if materialize_images:
            messages = media.materialize_messages(messages)
        record = {
            "id": f"{session_id}:segment{segment_index}:{len(records)}",
            "messages": messages,
            "metadata": {
                "mode": "transcript",
                "session_id": session_id,
                "source_segment": segment_index,
                "source": source,
                "assistant_request_id": request_id,
                "context_compacted": bool(
                    segment_index > 0
                    or (request and isinstance(request.get("segment"), int)
                        and request["segment"] > 0)),
            },
        }
        if isinstance(tools, list) and tools:
            record["tools"] = tools
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def resolve_session_path(session_ref, cache_dir=None):
    path = persistence.resolve_session_dir(session_ref, cache_dir)
    if not path or not os.path.isdir(path):
        raise ValueError(f"session directory not found: {session_ref}")
    return os.path.abspath(path)


def choose_mode(session_dir, mode="auto"):
    if mode in ("exact", "transcript"):
        return mode
    events = event_log.load_events(session_dir)
    responses = {}
    for event in events:
        if event.get("type") == "llm_response" and event.get("request_id"):
            responses.setdefault(event["request_id"], []).append(event)
    for event in events:
        if event.get("type") != "llm_request":
            continue
        if (event.get("purpose") or "main") != "main":
            continue
        request_id = event.get("request_id")
        candidates = responses.get(request_id) or []
        if not candidates:
            continue
        response = candidates[0]
        if (response.get("ok", True)
                and response.get("finish_reason") != "length"
                and (response.get("content")
                     or response.get("tool_calls"))):
            return "exact"
    return "transcript"


def export_session(session_ref, out_path, *, cache_dir=None, mode="auto",
                   include_aux=False, include_failed=False,
                   exclude_compacted=False, include_reasoning=True,
                   materialize_images=False):
    session_dir = resolve_session_path(session_ref, cache_dir)
    chosen = choose_mode(session_dir, mode)
    stats = {}
    if chosen == "exact":
        records = export_exact(
            session_dir, include_aux=include_aux,
            include_failed=include_failed,
            exclude_compacted=exclude_compacted,
            include_reasoning=include_reasoning,
            materialize_images=materialize_images, stats=stats)
    else:
        records = export_transcript(
            session_dir, include_aux=include_aux,
            include_failed=include_failed,
            exclude_compacted=exclude_compacted,
            include_reasoning=include_reasoning,
            materialize_images=materialize_images, stats=stats)
    lines = [event_log.canonical_json(record) for record in records]
    payload = "".join(line + "\n" for line in lines)
    if out_path == "-":
        sys.stdout.write(payload)
        sys.stdout.flush()
    else:
        out_path = os.path.abspath(os.path.expanduser(out_path))
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
    warnings = []
    if stats.get("skipped_missing_blobs"):
        warnings.append(
            f"{stats['skipped_missing_blobs']} request(s) skipped because "
            "message/tool blobs were missing or corrupt")
    if stats.get("skipped_missing_responses"):
        warnings.append(
            f"{stats['skipped_missing_responses']} request(s) had no response")
    return {
        "session_dir": session_dir,
        "mode": chosen,
        "examples": len(records),
        "output": out_path,
        "stats": stats,
        "warnings": warnings,
    }
