# Prompt cutting and tool-grounded verification

Two opt-in features for reducing prompt cost and making completion checks
depend on actual tool evidence. Existing runs keep their previous behaviour
until the flags are used.

## Implemented

### 1. Per-request prompt cutting (`--prompt-cut-tokens N`)

`--prompt-cut-tokens N` sets an estimated-token budget for each main model
request. The request is built from a **copy** of the transcript; the persisted
history, compaction and resume files are untouched.

#### Prefix-cache-friendly default: `--prompt-cut-mode stable`

vLLM's automatic prefix cache matches **exact token prefixes**, block by block.
A prompt only gets a cache hit up to the first token that differs from a cached
request; every token after that position must be prefilled again. The cache
holds blocks of earlier variants until LRU eviction, so churning them also
wastes KV-cache capacity.

The original sliding design re-clipped a tool output every time it crossed the
"recent" boundary (`--prompt-cut-recent-tool-chars` -> `--prompt-cut-old-tool-chars`).
That changed a message about four tool exchanges back on almost every step, so
every request diverged from the previous prompt at that point and re-prefilled
the tail (the last few tool outputs plus newer turns). Under budget pressure it
rewrote many older messages at once, causing an even larger effective cache
flush. Cache blocks for all those variants remain in GPU memory until evicted.

`stable` mode (the default) instead makes the prompt append-only between
compactions:

1. every tool output is clipped to `--prompt-cut-old-tool-chars` the first time
   it is sent;
2. a per-session state dict remembers the exact content sent for each message,
   so later requests never rewrite an earlier message;
3. if a new message pushes the request over `--prompt-cut-tokens`, only the
   newly appended (not yet cached) tail is clipped further;
4. only if the frozen prefix itself is over budget does a one-time hard reset
   stub old tool outputs (newest first, preserving the newest
   `--prompt-cut-keep-tool-messages` first) and clip large old non-tool
   messages. The reset result is frozen too, so it happens rarely instead of
   moving a boundary every turn.

All message roles, `tool_calls`, `tool_call_id` and message counts are
preserved, so the result remains a valid chat request. The trade-off is that
`stable` mode does not keep the newest output at the larger
`--prompt-cut-recent-tool-chars` cap; raise
`--prompt-cut-old-tool-chars` if more per-output detail is needed.

Keep the old age-based behaviour for comparison with
`--prompt-cut-mode sliding`.

#### Sliding mode (`--prompt-cut-mode sliding`)

1. old tool outputs beyond the newest `--prompt-cut-keep-tool-messages` are
   clipped to `--prompt-cut-old-tool-chars` (head + tail, with a marker telling
   the model to re-run the tool if it needs the rest);
2. recent tool outputs are capped at `--prompt-cut-recent-tool-chars`;
3. if the request is still over budget, old tool outputs are reduced to a
   one-line stub and recent outputs are capped harder;
4. if still over, large old non-tool messages are clipped, protecting the
   system prompt, initial user request, goal/plan blocks and the newest
   messages.

### Interaction with compaction

Compaction runs **before** prompt cutting on every step and still inspects the
persisted transcript, not the clipped request copy. Its trigger is based on the
full stored transcript estimate versus the model/compaction context budget
(`--max-context-tokens`, derived from the model window), independent of
`--prompt-cut-tokens`. When compaction rolls the history over:

- the prompt-cut state is cleared because the message objects were replaced;
- the next request is clipped from the new summary + preserved tail;
- vLLM's prefix cache is fully invalidated by compaction itself (unavoidable),
  and a fresh stable prefix starts from the compacted transcript.

With `--compaction-strategy continuous_memory`, rollover pages old turns to the
append-only `continuous_memory.jsonl` log instead of summarising them. The log
receives every full message before prompt cutting clips the request copy, so
prompt cutting never shrinks what `memory_search`/`memory_read` can retrieve.
The rollover clears prompt-cut state and invalidates the prefix cache in the
same way as a summary rollover.

The server-reported prompt-token count of a clipped request describes only the
clipped request, so it is not used for compaction/context projection; the
projection uses the full-transcript estimate while cutting is active.

### 2. Bounded plan / review / verify prompts

`--verify-context-tokens N` bounds the transcript rendered into the plan,
review and `plan-verify2` prompts (the same `_bounded_conversation` helper used
by compaction). The newest messages and the initial user request are kept;
older content is clipped. `--verify-context-tokens 0` keeps the old full
transcript.

The review/verify prompts also put the fixed instructions, goal and
append-only conversation **before** the volatile evidence/plan blocks, so
repeated verification calls can reuse the cached conversation prefix instead
of invalidating it at the evidence block.

### 3. Tool-grounded verification

`--grounded-verify` adds ground-truth evidence to the completion verifier
prompt:

- the most recent tool outputs;
- a read-only `git status --short` / `git diff --stat` snapshot when the
  allowed directory is a git repository.

`--verify-command CMD` (repeatable) runs an explicit acceptance command in
`--allowed-dir` before verification and includes its exit code and output. A
non-zero / timed-out / failed verification command **short-circuits the
verifier and forces the plan to be marked unfinished**, without an LLM call.

The verifier prompt now says to treat `TOOL EVIDENCE` as ground truth and not
to award `DONE` from the assistant's claim alone.

**Privacy note:** verifier requests are logged to the session event log like
other model requests, so collected tool outputs, git status/diff, and
`--verify-command` stdout/stderr can appear in `event_blobs`/`events.jsonl`.
The event log redacts the active API key, secret-looking environment values,
bearer tokens and URL credentials before writing, but arbitrary command output
can still contain sensitive data. Avoid printing secrets from
`--verify-command` if session logs may be exported or shared. Verification
commands run in their own process group and are terminated on timeout or
protocol cancellation.

## Features considered for a later pass

- **Sharing the main prompt prefix with meta-calls**: plan/review/verify calls
  are still sent as one flattened user prompt with no tools, so they share the
  cache only with previous same-template meta-calls, not with the immediately
  preceding main agent request (the tool schema changes the chat-template
  prefix). Sending the same system/tools/messages and appending the meta
  instruction at the tail would let them reuse almost the whole main prefix.
- **Rolling summary** maintained incrementally, instead of waiting for the
  compaction threshold.
- **Semantic context selection** (`predict-messages` style) using a small model
  to choose which old messages/tool outputs are worth keeping.
- **Model-tiered meta-calls**: use a cheaper model for planning, review and
  verification; keep the strong model for code edits.
- **Structured no-progress detection**: abort when repeated identical tool
  failures or unchanged files/tests show a dead end.
- **Per-task token budget** with early stopping on blocked environment checks
  (QEMU/network/missing dependency).
- **Tool-schema trimming**: send only the tools relevant to the current phase
  (currently all tools are sent on every call).

## Usage

```bash
mini-code --prompt "..." --plan --plan-strategy plan-verify2 --strict-verify \
  --prompt-cut-tokens 32000 --prompt-cut-mode stable \
  --verify-context-tokens 12000 \
  --grounded-verify --verify-command "pytest -q"
```

Tests: `tests/test_advanced_features.py::PromptCutTest` and
`GroundedVerificationTest`.
