# Headless protocol mode (`--protocol`)

`mini-code --protocol` runs the normal agent loop without a terminal UI. It
speaks newline-delimited JSON (NDJSON) on stdin/stdout, so the same protocol
works over a local pipe or `ssh -T host mini-code --protocol`.

* **stdout**: one JSON event object per line, UTF-8, no ANSI escapes, no other
  output.
* **stdin**: one JSON command object per line.
* **stderr**: diagnostics only.

The transport is deliberately dumb — the session runs on the host that owns the
working tree, and a frontend (such as MoonOceans Agent) can be a thin local hub.

## Starting a session

```bash
mini-code --protocol --allowed-dir /path/to/project --model ... --url ...
mini-code --protocol --allowed-dir /path/to/project --restore-session <id>
```

Startup never asks the resume/settings wizard in protocol mode. Pass
`--restore-session <id|dir>` (or `--load-last-session`) to resume; otherwise a
fresh session is created. Standard flags work as usual (`--ask-permission`,
`--sudo`, `--enable-shell`, `--auto-mode`, `--plan`, `--dynamic-todo-tracking`,
`--background`, `--enable-subagents`, `--skills`, `--tools-dir`, ...).

Once the session exists mini-code emits a `ready` event with the session id,
resolved configuration/state, and (for restored sessions) the visible
transcript.

```bash
mini-code --list-sessions [--cache-dir DIR] [--allowed-dir DIR]
```

prints one JSON object `{"protocol": 1, "sessions": [...]}` with metadata for
each restorable session (id, title preview, turn count, updated time, usage,
and the recorded `allowed_dir`/`model`/`server_url` when available). Session
metadata is written to `<session_dir>/session_info.json` by protocol sessions.

## Client → server commands

Every message is a JSON object with a `type` field.

| Message | Fields | Meaning |
| --- | --- | --- |
| `prompt` | `id?`, `text` | Run a user turn. Text starting with `/` is handled as a slash command (`/help`, `/plan`, `/context`, `/history`, `/reset`, ...). |
| `response` | `id`, `value` | Answer a pending `permission.request`, `choice.request` or `input.request`. Permission values are booleans or `allow` / `deny` / `always` (see below); choice values are the 1-based index (or option text); input values are strings. |
| `cancel` | `id?` | Cancel the current turn / pending request without ending the session. |
| `command` `pause` | `id?` | Request a cooperative pause at the next safe turn boundary. Read-only commands are answered immediately; mutating commands such as `settings.set` are handled in order while paused. |
| `command` `resume` | `id?` | Resume a paused turn after settings/commands were applied. |
| `command` | `id`, `command`, extra fields | Control command (see below). |
| `ping` | `id?` | Liveness check; answered with `pong`. |

### Control commands

| `command` | Extra fields | Result |
| --- | --- | --- |
| `state` | — | `result.state` snapshot (see below). |
| `transcript.get` | — | `result.messages` (exported transcript). |
| `settings.list` | — | `result.settings` rows (grouped by `group`, with `kind`/`choices`). |
| `settings.set` | `changes` object | Applies settings (same parser as `/settings`), emits a fresh `state`, returns `ok`. |
| `sessions.list` | — | `result.sessions` under the configured cache dir. |
| `plan.get` / `todo.get` / `background.list` / `context.get` | — | Current values. |
| `history.list` | — | Recorder rows. |
| `queue.list` | — | `result.queued`: prompts still waiting behind the running turn, oldest first (`[{id, text}]`). Answered immediately, including mid-turn. |
| `queue.reorder` | `ids` array | Reorder those prompts to the given ids. Named prompts come first in that order, unnamed ones keep their relative order after them; queued commands keep their positions. Returns `result.ids`. |
| `queue.cancel` | `prompt_id` | Drop one queued prompt before it runs. Returns `result.cancelled` and the remaining `result.queued`. |
| `reset` | `turn` | Rewind to a recorded turn. |
| `expand` | `index` | Most recent tool call detail event. |
| `quit` | — | Graceful shutdown after persisting the session. |
| `pause` / `resume` | — | Cooperative pause/resume of the active turn (see above). |
| `ping` | — | `result` ok. |

## Server → client events

Each event has a `type`. Common events:

| Event | Notes |
| --- | --- |
| `ready` | `protocol`, `version`, `session_id`, `restored`, `state`, `transcript`. |
| `state` | Full snapshot: `session_id`, `session_dir`, `allowed_dir`, `model`, `server_url`, `display_mode`, feature flags, `skills` (available `.mini` skill metadata), `plan`, `goal`, `todos`, `background_tasks`, `usage`, `segment_usage`, `context` (`fraction`, `projected_tokens`, `estimated_tokens`, `window`, `limit`, `breakdown` mapping categories to token estimates, with tool outputs split per tool and skill.md file contents in their own category), `busy`, `paused`. |
| `user.message` | Echo of the accepted prompt. |
| `turn.start` / `turn.end` | Lifecycle of one user turn; `turn.end.cancelled` is true after a cancel. |
| `paused` / `resumed` | The active turn is paused at a safe boundary (`state` included) / resumed after settings changes. |
| `assistant.delta` / `reasoning.delta` | Streamed model output chunks (OpenAI streaming is used when the server supports it). |
| `assistant.message` | Final assistant text for a step. |
| `tool.start` / `tool.end` | Structured tool call events: `call_id`, `name`, `params`, and on end `result`, `ok`, `cancelled`, `duration`. |
| `permission.request` | `id`, `name`, `params`, `params_text`, `shell_cmd`, `tier`, `reason`. |
| `choice.request` / `input.request` | `id`, `title`/`options`/`default` or `prompt`/`secret`. |
| `status` | Activity indicator: `kind` (`thinking`/`tool_call`), `active`, `message`. |
| `note` | `level` (`info`/`ok`/`warn`/`error`) and `message`. |
| `panel` | Rendered command output (`plan`, `context`, `background`, `todo`, `box`). |
| `history.list` / `history.detail` | `/history` command output. |
| `usage` | Per-call token usage and `llm_calls` total. |
| `turn` | Non-assistant turn text (rare; the UI normally uses the explicit events). |
| `result` | Response to a `command` message (`id`, `ok`, plus command-specific fields). |
| `pong`, `error`, `ack` | Transport acknowledgements / diagnostics. |
| `farewell`, `shutdown` | End-of-session events. |

Transcript entries (`ready.transcript` and `transcript.get`) carry
`created_at` (epoch seconds) when mini-code recorded the message, so a resumed
session — a client reattaching, an SSH session restored on open — can show when
each turn happened. The field is transcript-only: it is stripped before a
request is sent to the model.

If stdin reaches EOF (the frontend or SSH connection went away), the pending
turn is cancelled and the process persists the session and exits. Sessions are
persisted after every turn, so a dropped transport can be resumed with
`--restore-session <session_id>`.

## Tool extensibility (`--tools-dir`)

Extra tools can be loaded from Python files via `--tools-dir <file-or-dir>`
(repeatable, or `MINI_CODE_TOOLS_DIR`). A tool module may define
`register(registry)` and/or a `TOOLS` mapping:

```python
def send_mail(to, subject="", body=""):
    """Send an email."""
    return f"sent {subject!r} to {to}"

TOOLS = {
    "send_mail": {
        "handler": send_mail,
        "description": "Send an email.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to"],
        },
        "requires_permission": True,
    },
}
```

Tools registered without explicit `parameters` have their JSON schema derived
from the handler signature, the same way built-in tools do. Tools flagged
`requires_permission` go through the normal permission request flow. Duplicate
tool names are rejected (external providers cannot shadow built-ins),
sub-agents participate in the same allow/forbid filtering, and `--tools-dir`
is inherited by sub-agents. Provider load errors are isolated, reported as
notes, and surfaced in state as `tool_provider_errors`.

## Permission responses

A `permission.request` must be answered with a strict value:

- `true` / `"allow"` / `"yes"` — allow this call only;
- `false` / `"deny"` / `"no"` — deny this call;
- `"always"` — allow this tool for the rest of the session without further
  prompts. This is **session-scoped and per-tool**: it does not persist any
  setting, does not enable Sudo mode, and destructive DENY-tier commands are
  still refused. The session emits `permission.always_allow` with
  `{"name": tool, "scope": "session"}` and includes `always_allowed_tools` in
  state.

Other values are rejected with a warning note and treated as a denial.

## Cancellation semantics

`cancel` sets a cooperative cancel flag (checked while streaming socket reads
and between steps) and falls back to an async interrupt if a tool is blocking.
If cancellation lands mid-tool-batch, any unanswered `tool_calls` receive
synthetic `"Error: cancelled by user."` tool results before the transcript is
saved, so the next LLM request remains valid.
