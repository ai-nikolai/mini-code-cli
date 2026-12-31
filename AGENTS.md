# mini-code-cli — agent card

The engine. A zero-dependency, stdlib-only coding agent CLI, and the thing
[MoonOceans Agent](../MoonOceansAgent) drives over `--protocol`. Read the
companion card in `../MoonOceansAgent/AGENTS.md` before touching the protocol.

Design docs worth reading before a change: `docs/ARCHITECTURE.md` (module map,
on-disk session state, sub-agents), `docs/PROTOCOL.md` (the contract with the
app), `docs/SETTINGS.md`, `docs/TRAINING.md`, `README_PROMPT_BUDGET.md`.

## Ground rules

- **Stdlib only.** `dependencies = []`; no third-party imports anywhere in
  `mini_code_cli/`. This is what makes the remote zipapp upload viable and the
  wheel tiny.
- **Tools never raise.** Every tool returns a string. Outputs are bounded:
  file tools 100k characters, `glob` 2000 matches, shell output over 50k is
  capped in the reply and written in full to `.mini/tool-output/` for
  `read_file`/`grep`.
- **New tools are a two-file change.** Add the function to `tools.py` (the
  schema is introspected from the signature) *and* add every path-bearing
  argument to `_FILE_TOOL_PATH_ARGS` in `sandbox.py`, or the sandbox will not
  cover it.
- **Sandbox fails closed.** `path_within` uses `realpath` + `commonpath` and
  returns False for incomparable paths (Windows drives). `--allowed-dir` covers
  **file tools**, not the shell.
- **The shell classifier is always enforced** — DENY tier commands are refused
  even in auto-mode and with `--sudo`. It is documented as a heuristic, not a
  sandbox; do not describe it as one.
- **Restore refuses, it never repairs.** A session folder must have a valid
  `summary_history.json` whose last record names a readable `history_{n}.json`.
  Anything else is refused with a reason and a fresh session starts. Records are
  never dropped, clamped or renumbered.
- **Writes are atomic** (temp file + `os.replace`).
- **Compaction is token-only**, never message-count, and always carries the
  in-flight turn across the rollover. Old segments are closed, not rewritten.
- **Settings live in the cache**, `<cache-dir>/<session-id>/settings.json` —
  never in the project's `.mini`.
- **`/reset` semantics**: a bare `/reset` destroys nothing; `/reset <n>` rewinds,
  truncating the target segment and deleting every higher
  `history_{m}.json`/`usage_{m}.json`. Token usage is never rolled back.
- `read_website` rejects non-public hosts unless `MINI_CODE_ALLOW_PRIVATE_URLS=1`.

## The contract with MoonOceans Agent

`mini-code --protocol` speaks NDJSON on stdin/stdout, so the same code path runs
over a local pipe or `ssh -T`. `docs/PROTOCOL.md` is the contract:

- Every client command and server event there is consumed by the desktop app.
  Adding an event is a protocol change: update `docs/PROTOCOL.md`, and remember
  the app pins an **exact** mini-code version.
- Session metadata written for the app: `session_info.json`, `--list-sessions`,
  `summary_history.json`, `settings.json`, `events.jsonl`.
- `_skills_snapshot()` reports skills **on disk even when `--skills` is off**
  (the flag governs whether the agent may *use* them, not whether they exist) —
  this is the 0.3.16.0 contract, and clients depend on it.

## Commands

```bash
python3 scripts/lint.py                                  # 60 files, stdlib only
python3 -m unittest discover -s tests -p "test_*.py"     # 579 tests
```

Note `discover -s tests` is not optional: the test modules import each other by
bare name (`from test_e2e_agent_loop import ...`), so running a module directly
fails unless `tests/` is on the path.

**Six `test_tui.TuiConsolePtyTest` tests fail on a macOS laptop and pass in CI
on Ubuntu** — they assert on real-PTY escape sequences that differ per platform.
Known and expected locally; do not "fix" the product for them, and do not read a
local red suite as a regression until you check whether those six are the only
failures.

## Extension points

| Change | Where |
| --- | --- |
| a new tool | `tools.py` + `sandbox._FILE_TOOL_PATH_ARGS` |
| a new sub-agent | subclass `SubAgent` in `subagents/`, then `register()` |
| a compaction strategy | `compaction.py` (registry) |
| a runtime recovery strategy | `recovery.py` |
| a session setting | `settings.py` (schema, help, choices, presets) |
| slash commands / in-session UI | `agent_loop.py::_handle_command`, `ui.py`, `tui.py` |
| prompt text | `prompts.py` |
| the app-facing protocol | `protocol.py` + `docs/PROTOCOL.md` |

Sub-agents inherit the parent's permissions by **intersection** and the tool
allowlist is enforced on the nested session's dispatch table, not just in the
prompt. Children cannot spawn further sub-agents.

## Release

Versions are four-part (`0.3.16.0`):

```bash
$EDITOR pyproject.toml          # version = "0.3.17.0"
git commit -am "release: 0.3.17.0" && git push origin main
python3 scripts/push_version_tag.py    # annotated tag, refuses if HEAD != origin/main
```

The `Release` workflow builds sdist + wheel, runs `twine check`, and attaches
them to a GitHub release — it does **not** publish to PyPI (manual, and it must
happen before the MoonOceans release that pins the version).

## Incidents — why this code looks the way it does

- **A behaviour change shipped without its test update and CI went red on all
  three Pythons.** `5afc269` intentionally changed `_skills_snapshot()` to list
  skills while disabled; the old test
  (`test_available_skills_empty_when_disabled`) still asserted the previous
  contract, so the `Test` step failed everywhere while lint and the other 578
  tests passed. `c9b45e8` renamed it to
  `test_available_skills_listed_even_when_disabled`.
  *Rule: when you change what a behaviour guarantees, change its test in the
  same commit.*
- Session restore used to guess: rebuilt recorders, invented turn boundaries and
  fell back to a single-file `history.json`. All removed — a rebuilt session
  behaved differently under `/reset` than a recorded one. Do not reintroduce a
  repair path.
- Compaction used to be able to summarise away the message just typed. The
  in-flight tail (`_in_flight_tail`, with loop-injected plan prompts skipped) is
  the fix; keep it.

## Known debt

- **`agent_loop.py` is 5,557 lines and `AgentSession` alone is 4,562 lines with
  131 methods** (`_step` 290, `__init__` 189, `_handle_settings_command` 187,
  `_run_one_tool_call` 166; eight methods over 100 lines). `docs/ARCHITECTURE.md`
  says the loop was split into small single-concern modules — that happened for
  ~25 concerns, but the residual class is the god object. Put new logic in its
  own module and only *wire* it from the loop; do not grow `AgentSession`.
- ~60 broad `except Exception:` blocks, mostly deliberate ("tools never raise",
  best-effort persistence) — but they hide real errors when something new breaks.
- `--skills` executes arbitrary Python via `run_skill` **even without
  `--enable-shell`**; the README warns about it, and it should stay warned about.
