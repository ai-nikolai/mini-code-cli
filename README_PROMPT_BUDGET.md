# Prompt cutting and tool-grounded verification

Two opt-in features for reducing prompt cost and making completion checks
depend on actual tool evidence. Existing runs keep their previous behaviour
until the flags are used.

## Implemented

### 1. Per-request prompt cutting

`--prompt-cut-tokens N` sets an estimated-token budget for each main model
request. The request is built from a **copy** of the transcript; the persisted
history, compaction and resume files are untouched.

The cutting works in stages:

1. old tool outputs beyond the newest `--prompt-cut-keep-tool-messages` are
   clipped to `--prompt-cut-old-tool-chars` (head + tail, with a marker telling
   the model to re-run the tool if it needs the rest);
2. recent tool outputs are capped at `--prompt-cut-recent-tool-chars`;
3. if the request is still over budget, old tool outputs are reduced to a
   one-line stub and recent outputs are capped harder;
4. if still over, large old non-tool messages are clipped, protecting the
   system prompt, initial user request, goal/plan blocks and the newest
   messages.

All message roles, `tool_calls`, `tool_call_id` and message counts are
preserved, so the result remains a valid chat request.

### 2. Bounded plan / review / verify prompts

`--verify-context-tokens N` bounds the transcript rendered into the plan,
review and `plan-verify2` prompts (the same `_bounded_conversation` helper used
by compaction). The newest messages and the initial user request are kept;
older content is clipped. `--verify-context-tokens 0` keeps the old full
transcript.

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

## Features considered for a later pass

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
- **Prefix-cache-aware prompt ordering**: keep stable system/tool prefixes and
  append the changing tail.

## Usage

```bash
mini-code --prompt "..." --plan --plan-strategy plan-verify2 --strict-verify \
  --prompt-cut-tokens 32000 --verify-context-tokens 12000 \
  --grounded-verify --verify-command "pytest -q"
```

Tests: `tests/test_advanced_features.py::PromptCutTest` and
`GroundedVerificationTest`.
