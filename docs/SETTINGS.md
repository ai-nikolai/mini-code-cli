# Session settings reference

Every session stores its settings in `<cache-dir>/<session-id>/settings.json`
(mode 0600). The schema below is the single source of truth: the Python API
(`mini_code_cli.settings.schema()`), `/settings`, `mini-code --protocol`
`settings.list` and frontends all use the same names, labels, help text and
choice descriptions.

Library helpers: `settings.load_settings_file(session_dir)` and
`settings.save_settings_file(session_dir, value)`.

The `settings.json` layout is `{"version": 2, "values": {...},
"api_keys": {"<url>|<model>": "<key>"}, "api_key_envs": {...}}`.
API keys are scoped per endpoint + model and never returned by the protocol
(only a masked display value is shown). Model-specific overrides live in
the **Model & connection** group; frontends may collapse that group when
providers are managed globally. Display settings are the final group.

## Model & connection

| Setting | Label | Help | Choices |
| --- | --- | --- | --- |
| `model` | Model | Model id served by the endpoint. Leave blank to let mini-code detect one. |  |
| `url` | Server URL | OpenAI-compatible chat-completions endpoint, e.g. http://localhost:30000 or https://api.deepseek.com. |  |
| `api-key` | API key | Stored with this session by mini-code in settings.json (mode 0600). Prefer providers to manage keys. |  |

## Generation

| Setting | Label | Help | Choices |
| --- | --- | --- | --- |
| `temperature` | Temperature | Sampling temperature for model replies (0 = deterministic). |  |
| `max-tokens` | Max reply tokens | Maximum output tokens per reply. Blank derives the default from the model. |  |
| `max-context-tokens` | Compaction budget | Input-token budget before history is compacted. Blank derives it from the model context window minus reply reserve. |  |

## Planning

| Setting | Label | Help | Choices |
| --- | --- | --- | --- |
| `plan` | Plan mode | Keep CURRENT_GOAL.md and CURRENT_PLAN.md and run planning/verification steps. |  |
| `plan-strategy` | Plan strategy | How plan mode authors, reviews and verifies plans. | `plan-verify-step` — Author a plan, review it, and always run one final step; `plan-verify` — Author a plan, review it when work settles, and keep the final step only when it calls a tool; `plan-verify2` — Author a plan, verify work with a machine-readable DONE/INCOMPLETE verdict, and skip the final step on DONE; `open-plan` — The agent maintains its own plan document under the working directory; the loop does not author or review it |
| `strict-verify` | Strict verification | Use evidence-based verification prompts for planning/review stages; unproven requirements count as unfinished. |  |
| `allow-nudge` | Allow continuation nudge | In plan mode, ask text-only replies to continue (or answer DONE) before reviewing the plan. |  |
| `nudge-limit` | Nudge limit | Maximum continuation nudges per text-only stop. |  |

## Compaction

| Setting | Label | Help | Choices |
| --- | --- | --- | --- |
| `compaction-strategy` | Compaction strategy | What survives when history is compacted at the context limit. | `summarise` — Summary only (default): replace older turns with an LLM-written summary; `predict-files` — Summary plus re-reading the files the model predicts it still needs; `predict-messages` — Summary plus the original messages the model predicts are worth keeping; `continuous_memory` — No summary: page old turns to an append-only log and retrieve them with memory_search/memory_read/memory_tail |

## Tools & permissions

| Setting | Label | Help | Choices |
| --- | --- | --- | --- |
| `enable-shell` | Shell execution | Allow run_shell_command. Destructive commands are still refused and risky ones ask for confirmation. |  |
| `full-file-access` | Full File Access Mode | Allow file tools and shell working directories to access paths outside --allowed-dir (useful on SSH hosts). Shell safety and permission prompts still apply. |  |
| `enable-subagents` | Sub-agents | Expose built-in sub-agent tools that delegate work to nested sessions. |  |
| `enable-skills` | Skills | Expose .mini skills tools, including run_skill (Python execution in the skill directory). |  |
| `sudo` | Sudo mode | Skip permission prompts for non-destructive tool calls. DENY-tier commands are still blocked. |  |
| `ask-permission` | Ask permission | Ask for approval before every tool call. |  |
| `background` | Background tasks | Allow long-running shell commands and sub-agents via the background tool. |  |

## Runtime limits

| Setting | Label | Help | Choices |
| --- | --- | --- | --- |
| `tool-timeout` | Tool timeout (seconds) | Wall-clock limit for a single tool call. When a shell command times out, mini-code offers to raise this through 300s and 600s (capped at 600s). |  |
| `llm-timeout` | LLM timeout (seconds) | HTTP timeout for model server requests (reasoning models can be slow). |  |

## Agent behaviour

| Setting | Label | Help | Choices |
| --- | --- | --- | --- |
| `runtime-strategy` | Recovery strategy | How the loop reacts when a tool call fails repeatedly. | `normal` — No automatic recovery prompts; `prompt-change` — After 3 consecutive failures, prompt the model to rethink its approach; `prompt-change-plan` — Same as prompt-change, and also start a fresh plan for the current goal |
| `dynamic-todo-tracking` | Todo tracking | Expose todo_write / todo_update / todo_list backed by a session-local todo list. |  |
| `auto-mode` | Auto mode | Keep calling the model through tool steps until no tool calls remain. |  |
| `scratchpad` | Scratchpad | Give the agent .mini/SCRATCHPAD.md and permission to create scratch files. |  |

## Display

| Setting | Label | Help | Choices |
| --- | --- | --- | --- |
| `display-mode` | Display mode | How much of the agent's working is shown. | `normal` — Show user/assistant turns plus compact tool summaries, warnings and errors; `verbose` — Show full tool parameters/results, informational notes and token usage; `collapsed` — Show one live workings line that overwrites itself as work proceeds, then only the text output |

## Immutable settings

These are fixed at process/session startup and cannot be changed with
`settings.set`:

- `tui` — fixed-screen UI
- `allowed-dir` — file-tool sandbox
- `cache-dir` — session storage
- `session-namespace` — session storage suffix (`.mini-<name>`)
- `restore-session` — restore target
- `load-last-session` — resume mode
- `prompt` — initial prompt
- `system-prompt` — custom system prompt
- `agent-md` — extra agent instructions

## Presets

- `--all` enables: `auto_mode`, `background`, `enable_shell`, `enable_skills`, `enable_subagents`, `plan`, `sudo`
- `--super` enables the workflow preset: `allow_nudge`, `ask_permission`, `auto_mode`, `background`, `compaction_strategy`, `display_mode`, `dynamic_todo_tracking`, `enable_shell`, `enable_skills`, `enable_subagents`, `llm_timeout`, `nudge_limit`, `plan`, `plan_strategy`, `runtime_strategy`, `scratchpad`, `strict_verify`, `sudo`, `tool_timeout`
