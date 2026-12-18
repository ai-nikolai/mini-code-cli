# Session event log & training-data export

`history_{n}.json` alone is not enough to build clean fine-tuning data: it
does not record mid-session settings changes, exact LLM requests/tool schemas,
loop-injected messages vs. real user turns, per-call usage/errors, or resets.
mini-code therefore writes an append-only **sidecar event log** next to the
restorable session files. Existing history formats and restore behaviour are
unchanged.

## Files written in a session directory

* **`events.jsonl`** — one JSON object per line, ordered by `seq`:
  * `session_start` — session id, mini-code version, resolved model/server URL,
    redacted settings snapshot, feature flags, tool-schema blob hash/names,
    system-prompt blob hash, restored flag;
  * `settings_change` — old → new values for changed settings, model/server URL
    before/after, whether the API key changed (never the key itself), and fresh
    tool/system-prompt snapshot hashes;
  * `llm_request` — `request_id`, `purpose` (`main`, `plan_author`,
    `recovery_plan`, `plan_review`, `plan_verify`, `compaction_summary`,
    `compaction_predict_files`, `compaction_predict_messages`), model, server
    URL, temperature, max tokens, timeout, segment index, message count,
    message blob hashes, tool-schema blob hash, tool names;
  * `llm_response` — paired by `request_id`: ok/error, finish reason, usage,
    content, reasoning content, tool calls, duration;
  * `message` — provenance for an appended message: `source` (`user`,
    `assistant`, `tool`, `system`, `agent_md`, `plan`, `plan_review`,
    `plan_verify`, `nudge`, `recovery`, `image_note`, ...), segment, index,
    role, message blob hash; assistant messages also carry `request_id`;
  * `tool_call` / `tool_result` — call id, name, parameters, ok flag,
    result length/hash, duration;
  * `permission` — tool name, params/shell command, safety tier/reason, granted;
  * `compaction` — old/new segment, strategy, trigger reason, summary blob
    hash, message hashes + aligned provenance sources (`system`, `preserved`,
    `compaction_summary` or `compaction_checkpoint`,
    `compaction_predicted_files`/`messages`, `plan`, `kept_tail`), counts;
  * `reset` — target turn/segment/index, removed files, archived blobs for
    discarded segments and any trimmed tail;
  * `session_end` — final history index, segment count, total usage.
* **`event_blobs/<sha256>.json`** — canonical-JSON content-addressed message,
  system-prompt, tool-schema and archived segment blobs. Messages are stored
  once and referenced by hash, so exact requests are preserved without
  duplicating the full transcript on every call.

`events.jsonl`, `event_blobs/*` and the lock file are created with mode
`0600`. Before writing, a central redactor applies to events and blobs:

* the active API key and secret-looking environment variable values
  (`KEY`/`TOKEN`/`SECRET`/`PASSWORD`/`CREDENTIAL`) are replaced with
  `[REDACTED]`;
* bearer tokens are replaced with `Bearer [REDACTED]`;
* URL userinfo and query/fragment tokens are stripped from URLs.

Settings snapshots only include a boolean `api_key_present`. This is
best-effort: arbitrary prompt/tool content, error text or credentials that do
not match those patterns can still be recorded, so review exported training
data before sharing it.

## Exporting fine-tuning data

```bash
mini-code --export-training <session-dir|session-id> --export-out train.jsonl
```

Options:

* `--export-mode auto|exact|transcript` (default `auto`: exact when the session
  has logged LLM responses, otherwise reconstructed transcript);
* `--export-include-aux` — include auxiliary calls (plan/review/verify/
  compaction/prediction), not just `main`;
* `--export-include-failed` — keep failed, truncated (`finish_reason=length`)
  and empty responses;
* `--export-exclude-compacted` — skip examples whose prompt context included a
  compaction summary;
* `--export-materialize-images` — inline session image attachments as data
  URIs.

Each output line is:

```json
{
  "id": "<session-id>:<request-id>",
  "messages": ["...exact request messages...", {"role": "assistant", "content": "..."}],
  "tools": ["...tool schemas when available..."],
  "metadata": {
    "mode": "exact_request",
    "purpose": "main",
    "model": "...",
    "context_compacted": false,
    "synthetic_sources": [],
    "finish_reason": "stop",
    "usage": {},
    "session_id": "...",
    "request_id": "..."
  }
}
```

Library API: `mini_code_cli.training.export_session(...)`,
`export_exact(...)`, `export_transcript(...)`.

`export_session` returns `stats` (`skipped_missing_blobs`,
`skipped_missing_responses`) and a `warnings` list instead of silently
dropping unreadable requests. `include_reasoning=False` strips
`reasoning_content` from every exported message (including earlier turns), and
transcript mode with `include_failed=True` keeps empty/failed assistant turns.
Auto mode falls back to transcript unless the log has at least one usable main
request/response pair.

### Compaction / prompt-shortening behaviour

* **exact** mode emits one example per logged LLM call using the exact prompt
  the model saw (including tool schemas and any compaction summary) plus the
  recorded response. Compacted contexts are tagged
  `metadata.context_compacted=true` and `metadata.synthetic_sources` lists
  which synthetic inputs were present (`compaction_summary`, `plan`, ...);
  filter with `--export-exclude-compacted` if you only want uncompacted
  contexts.
* **transcript** mode reconstructs a clean conversation from all history
  segments: loop-injected and compaction-synthetic messages are skipped using
  event provenance (with a prefix fallback for legacy sessions), the in-flight
  tail duplicated across a compaction rollover is de-duplicated, and old
  segments provide the pre-compaction raw turns. It emits one example per
  assistant message, attaching tool schemas when the assistant message's
  provenance links back to a logged request.

Sub-agent child sessions live under
`<parent-session>/subagents/<name>/<child-session-id>/` and have their own
event log; export them separately if you want those trajectories too.

## Storage

The event log duplicates some data already in the history segment: assistant
responses appear inline in `events.jsonl`, message blobs store exact request
snapshots, and continuous-memory/prompt-cut variants add more blobs. For long
sessions, archive or delete old session folders when you no longer need them;
the original history files remain sufficient for restoring sessions.

## Legacy sessions

Sessions written before the event log have only `history_{n}.json` segments.
`--export-mode transcript` still exports them using role/prefix heuristics, but
exact settings history, tool schemas, per-call metadata and provenance for
older synthetic messages are not recoverable. New sessions record all of it.
