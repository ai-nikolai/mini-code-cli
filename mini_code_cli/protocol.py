"""Headless NDJSON protocol mode for mini-code.

``mini-code --protocol`` runs the same :class:`AgentSession` as the terminal UI,
but swaps the console for :class:`ProtocolConsole`, which emits machine-readable
events (one JSON object per line on stdout) and receives commands (one JSON
object per line on stdin).  The protocol is transport-agnostic: stdout/stdin can
be a local pipe or the stdio of ``ssh -T host mini-code --protocol``.

Design goals
------------
* **One JSON object per line**, UTF-8, no ANSI escapes, no other stdout output.
* **Reuse the whole agent loop** -- tools, permissions, persistence, planning,
  config, sub-agents, background tasks -- by implementing the ``Console``
  interface instead of forking the loop.
* **Explicit request/response** for every blocking interaction (permission
  confirmations, choices, free-text prompts) with stable ids, so a UI can render
  it as a form and answer asynchronously.
* **Cancellation** of an in-flight turn without killing the session; persisted
  state stays valid (dangling tool calls get synthetic cancelled results).

Client -> server messages
-------------------------
``{"type": "prompt", "id": "...", "text": "..."}``
    Submit a user prompt.  Text starting with ``/`` is handled as a slash
    command just like the interactive CLI.
``{"type": "command", "id": "...", "command": "...", ...}``
    Control command.  Supported: ``quit``, ``state``, ``transcript.get``,
    ``settings.list``, ``settings.set`` (``name``, ``value``),
    ``sessions.list``, ``plan.get``, ``todo.get``, ``background.list``,
    ``context.get``, ``history.list``, ``ping``.
``{"type": "response", "id": "...", "value": ...}``
    Answer a server request (see ``permission.request`` / ``choice.request`` /
    ``input.request``).  ``value`` is a boolean for permissions, the 1-based
    option index (or option string) for choices, and a string for inputs.
``{"type": "cancel", "id": "..."}``
    Cancel the in-flight turn / pending request.
``{"type": "ping", "id": "..."}`` -> ``{"type": "pong", "id": "..."}``.

Server -> client message types
------------------------------
``ready``, ``state``, ``user.message``, ``assistant.delta``,
``reasoning.delta``, ``assistant.message``, ``status``, ``note``,
``tool.start``, ``tool.end``, ``permission.request``, ``choice.request``,
``input.request``, ``panel``, ``history.list``, ``history.detail``, ``usage``,
``turn.start``, ``turn.end``, ``result``, ``error``, ``pong``, ``farewell``,
``shutdown``.

CLI helper: ``mini-code --list-sessions`` prints ``{"sessions": [...]}`` for the
configured ``--cache-dir`` so a client can populate a session rail without
starting an agent session.
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import uuid

from . import media
from . import tokens as tokens_mod
from . import ui
from .config import DEFAULT_CACHE_LOCATION

PROTOCOL_VERSION = 1

#: Read-only protocol commands that can be answered immediately even while an
#: agent turn is running. Mutating commands stay queued for the main loop so
#: they never change session state mid-turn.
IMMEDIATE_READ_COMMANDS = frozenset({
    "state",
    "transcript.get",
    "settings.list",
    "sessions.list",
    "plan.get",
    "todo.get",
    "background.list",
    "context.get",
    "history.list",
    "expand",
    "providers.list",
})

#: Commands that only touch the inbox (never session state), so they are answered
#: at once in every state - including the gap between a prompt being read and its
#: turn setting busy. Queueing them there would park them behind the whole turn,
#: which made "cancel this queued message" time out while the agent was thinking.
ALWAYS_IMMEDIATE_COMMANDS = frozenset({
    "queue.list",
    "queue.cancel",
    "queue.reorder",
})


class _Inbox:
    """The queue of incoming protocol messages.

    ``queue.Queue`` is FIFO-only, but a client that queued several prompts while
    a turn was running also needs to reorder them and drop one, so the pending
    messages live in a list guarded by a Condition. Non-prompt messages keep
    their positions: reordering prompts never moves a queued command.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._items = []

    def put(self, message):
        with self._condition:
            self._items.append(message)
            self._condition.notify()

    def get(self):
        with self._condition:
            while not self._items:
                self._condition.wait()
            return self._items.pop(0)

    def queued_prompts(self):
        with self._condition:
            return [m for m in self._items if m.get("type") == "prompt"]

    def cancel_prompt(self, prompt_id):
        key = str(prompt_id or "")
        if not key:
            return False
        with self._condition:
            keep = [m for m in self._items
                    if not (m.get("type") == "prompt"
                            and str(m.get("id")) == key)]
            removed = len(self._items) != len(keep)
            self._items = keep
            return removed

    def reorder_prompts(self, ids):
        """Reorder the queued prompts to the given ids, in place.

        Prompts named in ``ids`` come first in that order; any prompt the client
        did not name keeps its relative order after them. Returns the resulting
        prompt id order.
        """
        wanted = [str(i) for i in (ids or [])]
        with self._condition:
            prompts = [m for m in self._items if m.get("type") == "prompt"]
            if not prompts:
                return []
            by_id = {str(m.get("id")): m for m in prompts}
            ordered = []
            for key in wanted:
                item = by_id.pop(key, None)
                if item is not None:
                    ordered.append(item)
            ordered.extend(m for m in prompts if str(m.get("id")) in by_id)
            slots = [index for index, message in enumerate(self._items)
                     if message.get("type") == "prompt"]
            for index, message in zip(slots, ordered):
                self._items[index] = message
            return [str(m.get("id")) for m in ordered]


class TurnCancelled(Exception):
    """Raised on the session thread when the client cancels the current turn."""


def _interrupt_main_thread():
    """Raise KeyboardInterrupt on the main thread, even from blocking C calls.

    ``_thread.interrupt_main`` only sets a pending call, which a main thread
    blocked inside ``subprocess.communicate`` does not notice until the child
    exits.  A real SIGINT interrupts the syscall promptly; Python's default
    handler turns it into KeyboardInterrupt.
    """
    try:
        import signal
        os.kill(os.getpid(), signal.SIGINT)
    except Exception:
        try:
            import _thread
            _thread.interrupt_main()
        except Exception:
            pass


class _PendingRequest:
    __slots__ = ("event", "value", "cancelled")

    def __init__(self):
        self.event = threading.Event()
        self.value = None
        self.cancelled = False


class ProtocolConsole(ui.Console):
    """Render the agent loop as NDJSON events and read commands from stdin."""

    def __init__(self, input_stream=None, output_stream=None):
        super().__init__(stream=output_stream or sys.stdout, color=False,
                         unicode=False, verbose=True)
        self._in = input_stream if input_stream is not None else sys.stdin
        self._out = output_stream if output_stream is not None else sys.stdout
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending = {}
        self._inbox = _Inbox()
        self._busy_lock = threading.Lock()
        self._busy = False
        self._closed = False
        self._cancel_event = threading.Event()
        self._cancel_generation = 0
        self._counter = 0
        self._command_handler = None
        self._always_allow_handler = None
        self._pause_handler = None
        self._pause_requested = threading.Event()
        self._pause_active = threading.Event()
        self._deferred_messages = []
        self._parent_console = None
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    # -- transport ---------------------------------------------------------

    def emit_event(self, payload):
        """Write one NDJSON event line (thread-safe)."""
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with self._write_lock:
            try:
                self._out.write(line + "\n")
                self._out.flush()
            except (BrokenPipeError, ValueError, OSError):
                self._closed = True

    def next_id(self, prefix="req"):
        with self._write_lock:
            self._counter += 1
            return f"{prefix}-{self._counter}-{uuid.uuid4().hex[:6]}"

    def set_command_handler(self, handler):
        self._command_handler = handler

    def set_always_allow_handler(self, handler):
        self._always_allow_handler = handler

    def set_pause_handler(self, handler):
        self._pause_handler = handler

    def is_paused(self):
        return self._pause_active.is_set()

    def clear_pause_request(self):
        self._pause_requested.clear()

    def clear_paused(self):
        self._pause_active.clear()

    def next_paused_message(self):
        return self._inbox.get()

    def defer_message(self, message):
        self._deferred_messages.append(message)

    def restore_deferred(self):
        for message in self._deferred_messages:
            self._inbox.put(message)
        self._deferred_messages = []

    def pause_point(self):
        """Pause the current turn at a safe boundary if a pause was requested."""
        if not self._pause_requested.is_set() or self._closed:
            return
        self._pause_requested.clear()
        handler = self._pause_handler
        if handler is None or not self.is_busy():
            return
        self._pause_active.set()
        try:
            handler()
        finally:
            self._pause_active.clear()

    # -- queued prompts ----------------------------------------------------

    def queued_prompts(self):
        """Prompts waiting in the inbox, oldest first."""
        return self._inbox.queued_prompts()

    def cancel_queued_prompt(self, prompt_id):
        return self._inbox.cancel_prompt(prompt_id)

    def reorder_queued_prompts(self, ids):
        return self._inbox.reorder_prompts(ids)

    def set_busy(self, busy):
        with self._busy_lock:
            self._busy = bool(busy)

    def is_busy(self):
        with self._busy_lock:
            return self._busy

    def reset_cancel(self):
        self._cancel_generation += 1
        self._cancel_event.clear()

    def is_cancelled(self):
        return self._cancel_event.is_set()

    @property
    def cancel_generation(self):
        return self._cancel_generation

    def _read_loop(self):
        try:
            for raw in self._in:
                line = raw.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except (ValueError, TypeError) as exc:
                    self.emit_event({"type": "error",
                                     "message": f"invalid JSON: {exc}"})
                    continue
                if not isinstance(message, dict):
                    self.emit_event({"type": "error",
                                     "message": "command must be a JSON object"})
                    continue
                mtype = message.get("type")
                if mtype == "response":
                    self._resolve(message)
                elif mtype == "ping":
                    self.emit_event({"type": "pong", "id": message.get("id")})
                elif mtype == "cancel":
                    self._cancel(message)
                elif mtype == "command":
                    command = str(message.get("command") or "")
                    cid = message.get("id")
                    if command == "pause":
                        if self.is_busy():
                            if not self.is_paused():
                                self._pause_requested.set()
                            self.emit_event({
                                "type": "result", "id": cid, "ok": True,
                                "state": "paused" if self.is_paused() else "pausing",
                            })
                        else:
                            self.emit_event({
                                "type": "result", "id": cid, "ok": True,
                                "state": "idle",
                            })
                    elif command == "resume":
                        if self.is_paused():
                            self._inbox.put(message)
                        else:
                            self.emit_event({
                                "type": "result", "id": cid, "ok": True,
                                "state": "running",
                            })
                    elif (command in ALWAYS_IMMEDIATE_COMMANDS
                          and self._command_handler is not None):
                        threading.Thread(
                            target=self._run_immediate_command,
                            args=(self._command_handler, message),
                            daemon=True).start()
                    elif (command in IMMEDIATE_READ_COMMANDS
                          and self.is_busy() and not self.is_paused()
                          and self._command_handler is not None):
                        threading.Thread(
                            target=self._run_immediate_command,
                            args=(self._command_handler, message),
                            daemon=True).start()
                    else:
                        self._inbox.put(message)
                else:
                    self._inbox.put(message)
        finally:
            self._handle_disconnect()

    def _run_immediate_command(self, handler, message):
        try:
            handler(message)
        except Exception as exc:  # noqa: BLE001 - report as a command error
            self.emit_event({
                "type": "result", "id": message.get("id"), "ok": False,
                "error": str(exc),
            })

    def _resolve(self, message):
        rid = message.get("id")
        with self._pending_lock:
            pending = self._pending.get(rid)
        if pending is None:
            return
        if message.get("cancelled"):
            pending.cancelled = True
            pending.value = None
        else:
            pending.value = message.get("value")
        pending.event.set()

    def _cancel(self, message):
        with self._pending_lock:
            pending_list = list(self._pending.values())
        if pending_list:
            for pending in pending_list:
                pending.cancelled = True
                pending.value = None
                pending.event.set()
            return
        if self.is_busy():
            # Cooperative cancel for streaming sockets.  If the turn is still
            # running after a short grace period (e.g. a tool/subprocess is
            # blocking, where the streaming loop never gets to poll), raise an
            # async KeyboardInterrupt on the main thread as a fallback. The
            # generation guard prevents a late fallback from interrupting a
            # subsequent turn.
            self._cancel_event.set()
            generation = self._cancel_generation

            def _fallback_interrupt():
                time.sleep(0.5)
                if (self.is_busy() and self._cancel_event.is_set()
                        and self._cancel_generation == generation):
                    _interrupt_main_thread()

            threading.Thread(target=_fallback_interrupt, daemon=True).start()

    def _handle_disconnect(self):
        self._closed = True
        with self._pending_lock:
            pending_list = list(self._pending.values())
            for pending in pending_list:
                pending.cancelled = True
                pending.value = None
                pending.event.set()
        self._inbox.put({"type": "eof"})
        if self.is_busy():
            _interrupt_main_thread()

    # -- request / response ------------------------------------------------

    def request(self, mtype, payload):
        rid = payload["id"]
        pending = _PendingRequest()
        with self._pending_lock:
            self._pending[rid] = pending
        self.emit_event({"type": mtype, **payload})
        try:
            while not pending.event.wait(0.2):
                if self._closed:
                    pending.cancelled = True
                    break
        finally:
            with self._pending_lock:
                self._pending.pop(rid, None)
        if pending.cancelled:
            raise TurnCancelled()
        return pending.value

    def read_command(self):
        """Wait for the next prompt, handling control commands inline.

        Returns ``(keep_running, text)`` where ``text`` is a prompt string or
        ``None`` when the client sent EOF/disconnect or ``quit``.
        """
        while True:
            try:
                message = self._inbox.get()
            except KeyboardInterrupt:
                # A cancel raced with idle queue.wait; ignore and keep waiting.
                continue
            mtype = message.get("type")
            if mtype == "eof":
                return False, None
            if mtype == "prompt":
                if message.get("id") is not None:
                    self.emit_event({"type": "ack", "id": message.get("id")})
                text = message.get("text")
                if text is None:
                    text = message.get("value")
                return True, "" if text is None else str(text)
            if mtype == "command":
                handler = self._command_handler
                if handler is None:
                    self.emit_event({"type": "result",
                                     "id": message.get("id"), "ok": False,
                                     "error": "no command handler"})
                    continue
                keep = handler(message)
                if keep is False:
                    return False, None
                continue
            if mtype == "user_input":
                # Convenience alias for one-shot input responses sent as commands
                # without a pending request.  Treat like a prompt.
                return True, str(message.get("text") or "")
            self.emit_event({"type": "error",
                             "message": f"unknown command type {mtype!r}"})

    # -- Console overrides: no raw terminal output -------------------------

    @property
    def color_enabled(self):
        return False

    @property
    def unicode_enabled(self):
        return False

    @property
    def width(self):
        return 100

    def style(self, text, bold=False, dim=False, italic=False,
              underline=False, fg=None, bg=None):
        return text

    def glyph(self, name):
        return ""

    def emit(self, text=""):
        if text is None:
            return
        if not self.color_enabled:
            self.emit_event({"type": "note", "level": "info",
                             "message": str(text)})

    def rule(self, title=None, char="=", fg="cyan"):
        return

    def divider(self):
        return

    def short_divider(self, char="-", width=8, fg="gray"):
        return

    def clear_screen(self):
        return

    def clear_transient(self):
        return

    def emit_transient(self, text=""):
        return

    def box(self, lines, title=None, fg="cyan", min_width=None):
        return ""

    def print_box(self, lines, title=None, fg="cyan"):
        self.panel(title, lines)

    def panel(self, title, lines, panel="box"):
        self.emit_event({"type": "panel", "panel": panel,
                         "title": title or "",
                         "lines": [str(line) for line in (lines or [])]})

    def question_box(self, title, lines):
        self.panel(title, lines, panel="question")

    def plan_box(self, lines, title="Plan for the current goal"):
        self.panel(title, lines, panel="plan")

    def status_box(self, lines, title=None, fg="cyan", dim=False):
        panel = "box"
        low = (title or "").lower()
        if "plan" in low or "goal" in low:
            panel = "plan"
        elif "context" in low:
            panel = "context"
        elif "background" in low:
            panel = "background"
        elif "todo" in low:
            panel = "todo"
        self.panel(title, lines, panel=panel)

    def banner(self, title, lines, fg="cyan", min_width=None):
        self.panel(title, lines, panel="banner")

    def note(self, msg, level="info"):
        self.emit_event({"type": "note", "level": level,
                         "message": str(msg)})

    def turn(self, role, content, accent="cyan", badge=None, reasoning=None):
        # ``Assistant`` turns are the final reply; other roles are rendered by
        # the UI from explicit message events.  Keep this event so callers that
        # call console.turn directly still surface something useful.
        mtype = ("assistant.message" if str(role).lower() == "assistant"
                 else "turn")
        payload = {"type": mtype, "role": str(role),
                   "content": "" if content is None else str(content)}
        if badge:
            payload["badge"] = str(badge)
        if reasoning is not None:
            payload["reasoning_content"] = str(reasoning)
        self.emit_event(payload)

    def assistant_reasoning(self, reasoning):
        """Surface a reasoning-only model step (e.g. before a tool call)."""
        text = "" if reasoning is None else str(reasoning)
        if not text:
            return
        self.emit_event({"type": "assistant.message", "role": "Assistant",
                         "content": "", "reasoning_content": text})

    def context_bar(self, fraction, width=10, warn=0.60, danger=0.85):
        try:
            frac = float(fraction)
        except (TypeError, ValueError):
            return ""
        return f"{int(round(min(max(frac, 0.0), 1.0) * 100))}%"

    def start_thinking(self, message="Thinking"):
        self.emit_event({"type": "status", "kind": "thinking",
                         "active": True, "message": str(message)})

    def stop_thinking(self):
        self.emit_event({"type": "status", "kind": "thinking",
                         "active": False, "message": ""})

    def start_tool_call(self, message="calling tool", tool_name=None):
        self.emit_event({"type": "status", "kind": "tool_call",
                         "active": True, "message": str(message),
                         "tool": tool_name})

    def stop_tool_call(self):
        self.emit_event({"type": "status", "kind": "tool_call",
                         "active": False, "message": ""})

    def tool_group(self, name, params=None, result=None, status="ran"):
        self.emit_event({"type": "tool.detail", "name": name,
                         "params": params or {}, "result": result,
                         "status": status})

    def tool_call_display(self, name, params=None, result=None, transient=True):
        self._tool_history.append((name, params, result))
        # The agent loop emits structured tool.start / tool.end events around
        # execution; this hook only maintains /expand history.
        return

    def usage_inline(self, usage, llm_calls=None):
        return ""

    def usage_line(self, usage, transient=None, llm_calls=None):
        payload = {"type": "usage", "usage": dict(usage or {})}
        if llm_calls is not None:
            payload["llm_calls"] = llm_calls
        self.emit_event(payload)

    def usage_summary(self, stats):
        self.emit_event({"type": "usage.summary", "usage": dict(stats or {})})

    def history_list(self, rows, title="Conversation history", current=None):
        self.emit_event({"type": "history.list", "title": title,
                         "current": current,
                         "rows": [list(row) for row in (rows or [])]})

    def history_detail(self, record, messages, total=None):
        self.emit_event({"type": "history.detail", "record": record,
                         "messages": [_export_message(m) for m in messages],
                         "total": total})

    def welcome(self, *args, **kwargs):
        return

    def print_mark(self, *args, **kwargs):
        return

    def farewell(self, version, rows, sign_off=None):
        self.emit_event({"type": "farewell", "version": version,
                         "rows": [list(row) for row in rows],
                         "sign_off": sign_off or ""})

    def announce_api_key(self, *args, **kwargs):
        return

    def announce_shell(self, *args, **kwargs):
        return

    def expand_tool(self, index=1):
        try:
            index = max(int(index), 1)
        except (TypeError, ValueError):
            index = 1
        if not self._tool_history:
            self.note("No tool calls have run yet.", "warn")
            return
        if index > len(self._tool_history):
            self.note(f"No tool call {index} back; only "
                      f"{len(self._tool_history)} are remembered.", "warn")
            return
        name, params, result = self._tool_history[-index]
        self.tool_group(name, params, result)

    # -- interactive input -------------------------------------------------

    def read_line(self, prompt_text="", multiline=False, tui=False):
        if self.parent_console is not None:
            return self.parent_console.read_line(prompt_text,
                                                 multiline=multiline, tui=tui)
        rid = self.next_id("input")
        value = self.request("input.request", {
            "id": rid, "prompt": str(prompt_text), "secret": False})
        if value is None:
            return None
        return str(value)

    def read_secret(self, prompt_text="API key: "):
        if self.parent_console is not None:
            return self.parent_console.read_secret(prompt_text)
        rid = self.next_id("input")
        value = self.request("input.request", {
            "id": rid, "prompt": str(prompt_text), "secret": True})
        if value is None:
            return None
        return str(value)

    def choose(self, title, options, default=1, prompt="> ",
               allow_exit=False):
        options = list(options or [])
        if not options:
            return None
        rid = self.next_id("choice")
        value = self.request("choice.request", {
            "id": rid, "title": str(title or ""),
            "options": [str(o) for o in options],
            "default": default, "allow_exit": bool(allow_exit)})
        if value is None:
            return None
        if isinstance(value, bool):
            return default
        if isinstance(value, int):
            number = value
        else:
            text = str(value).strip()
            if allow_exit and text.lower() in ("exit", "back"):
                return None
            if not text:
                return default
            if text.isdigit():
                number = int(text)
            else:
                try:
                    number = [str(o).lower() for o in options].index(
                        text.lower()) + 1
                except ValueError:
                    return default
        if 1 <= number <= len(options):
            return number
        return default

    def _protocol_permission(self, name, params_str, shell_cmd, tier, reason):
        rid = self.next_id("perm")
        try:
            params = json.loads(params_str or "{}")
            if not isinstance(params, dict):
                params = {}
        except (ValueError, TypeError):
            params = {}
        value = self.request("permission.request", {
            "id": rid, "name": name, "params": params,
            "params_text": params_str or "",
            "shell_cmd": shell_cmd, "tier": tier, "reason": reason})
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            text = value.strip().lower()
            if text == "always":
                handler = getattr(self, "_always_allow_handler", None)
                if handler is None:
                    self.emit_event({
                        "type": "note", "level": "error",
                        "message": "always-allow is not supported by this session",
                    })
                    return False
                try:
                    handler(name)
                except Exception as exc:
                    self.emit_event({
                        "type": "note", "level": "error",
                        "message": f"always-allow handler failed: {exc}",
                    })
                    return False
                return True
            if text in ("allow", "yes", "y", "true"):
                return True
            if text in ("deny", "no", "n", "false"):
                return False
        self.emit_event({
            "type": "note", "level": "warn",
            "message": (
                f"invalid permission response {value!r}; expected a boolean "
                "or one of: allow, deny, always"),
        })
        return False

    def ask_permission(self, name, params_str, shell_cmd=None, tier=None,
                       reason=None):
        console = self.parent_console if self.parent_console is not None else self
        if isinstance(console, ProtocolConsole):
            return console._protocol_permission(name, params_str, shell_cmd,
                                                tier, reason)
        return super().ask_permission(name, params_str, shell_cmd, tier, reason)

    # -- streaming ---------------------------------------------------------

    def stream_delta(self, kind, text):
        if not text:
            return
        mtype = "reasoning.delta" if kind == "reasoning" else "assistant.delta"
        self.emit_event({"type": mtype, "text": text})

    def tool_call_started(self, call_id, name, params):
        self.emit_event({"type": "tool.start", "call_id": call_id,
                         "name": name, "params": params or {}})

    def tool_call_finished(self, call_id, name, params, result,
                           completed=True, duration=0.0):
        text = "" if result is None else str(result)
        ok = completed and not text.startswith((
            "Error", "User denied", "Command refused", "Refused"))
        self.emit_event({"type": "tool.end", "call_id": call_id,
                         "name": name, "params": params or {},
                         "result": text, "ok": bool(ok),
                         "cancelled": not completed,
                         "duration": round(float(duration or 0.0), 3)})


# ---------------------------------------------------------------------------
# serialisation helpers
# ---------------------------------------------------------------------------

def _export_message(message):
    """Convert one internal message dict to a UI-friendly transcript entry."""
    if not isinstance(message, dict):
        return {"role": "unknown", "content": ""}
    role = message.get("role", "unknown")
    content = media.content_text(message.get("content"))
    entry = {"role": role, "content": content or ""}
    if message.get("created_at") is not None:
        entry["created_at"] = message.get("created_at")
    if message.get("tool_call_id"):
        entry["tool_call_id"] = message.get("tool_call_id")
    calls = message.get("tool_calls") or []
    if calls:
        exported = []
        for call in calls:
            function = (call or {}).get("function") or {}
            raw_args = function.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (ValueError, TypeError):
                args = {"raw": raw_args}
            if not isinstance(args, dict):
                args = {"raw": args}
            exported.append({
                "id": (call or {}).get("id"),
                "name": function.get("name", "?"),
                "arguments": args,
            })
        entry["tool_calls"] = exported
    if message.get("reasoning_content") is not None:
        entry["reasoning_content"] = str(message.get("reasoning_content"))
    return entry


def transcript_messages(session):
    """Export the session transcript for the UI (skips the system prompt)."""
    exported = []
    for message in getattr(session, "messages", []) or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "system":
            continue
        exported.append(_export_message(message))
    return exported


SESSION_INFO_FILENAME = "session_info.json"


def _write_session_info(session):
    """Record session metadata MoonOceans Agent needs (e.g. the allowed dir)."""
    from .persistence import write_session_info
    return write_session_info(session)


def list_sessions(cache_dir=None, allowed_dir=None):
    """Return metadata for every restorable session under ``cache_dir``.

    Sorted newest first.  Never raises: unreadable/invalid folders are skipped.
    """
    from .persistence import (
        iter_session_dirs,
        load_summary_from_dir,
        load_history_with_index,
        load_total_usage_from_dir,
    )

    result = []
    last_ptr = None
    if allowed_dir:
        try:
            from .persistence import load_last_session_pointer
            last_ptr = load_last_session_pointer(allowed_dir)
        except Exception:
            last_ptr = None
    for directory in iter_session_dirs(cache_dir):
        name = os.path.basename(os.path.normpath(directory))
        summary = load_summary_from_dir(directory)
        if summary is None:
            continue
        preferred = 0
        if summary:
            last = summary[-1]
            if isinstance(last, dict):
                try:
                    preferred = int(last.get("history_file", 0))
                except (TypeError, ValueError):
                    preferred = 0
        messages, _ = load_history_with_index(directory, preferred)
        if messages is None:
            continue
        usage = load_total_usage_from_dir(directory)
        preview = ""
        user_turns = 0
        for message in messages:
            if not isinstance(message, dict):
                continue
            if message.get("role") == "user":
                text = media.content_text(message.get("content")).strip()
                if text:
                    user_turns += 1
                    if not preview:
                        preview = " ".join(text.split())[:160]
        try:
            updated = max(
                os.path.getmtime(os.path.join(directory, "summary_history.json")),
                os.path.getmtime(os.path.join(directory, f"history_{preferred}.json")),
            )
        except OSError:
            updated = os.path.getmtime(directory)
        info = {}
        try:
            with open(os.path.join(directory, SESSION_INFO_FILENAME), "r",
                      encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                info = loaded
        except (OSError, ValueError):
            info = {}
        # Ordinary CLI sessions created by older mini-code versions may lack
        # session_info.json; fall back to settings.json and the caller's
        # allowed_dir so they still restore cleanly.
        if not info:
            settings_info = {}
            try:
                with open(os.path.join(directory, "settings.json"), "r",
                          encoding="utf-8") as handle:
                    settings_payload = json.load(handle)
                values = settings_payload.get("values") or {}
                if isinstance(values, dict):
                    settings_info = values
            except (OSError, ValueError, AttributeError):
                settings_info = {}
            info = {
                "allowed_dir": allowed_dir,
                "model": settings_info.get("model"),
                "server_url": settings_info.get("url"),
            }
        result.append({
            "id": name,
            "path": directory,
            "title": preview or "(new session)",
            "turns": len(summary),
            "user_messages": user_turns,
            "updated_at": updated,
            "usage": usage,
            "allowed_dir": info.get("allowed_dir"),
            "model": info.get("model"),
            "server_url": info.get("server_url"),
            "is_last": bool(last_ptr and os.path.abspath(str(last_ptr)) == os.path.abspath(directory)),
        })
    result.sort(key=lambda item: item.get("updated_at", 0), reverse=True)
    return result


# ---------------------------------------------------------------------------
# ProtocolSession
# ---------------------------------------------------------------------------

def _make_session(args, console):
    from .agent_loop import AgentSession, _Abort

    class ProtocolSession(AgentSession):
        def __init__(self, args, console):
            super().__init__(args, console=console, defer_model=True)
            console.set_command_handler(self._handle_protocol_command)
            console.set_always_allow_handler(self._protocol_always_allow)
            console.set_pause_handler(self._paused_command_loop)

        def _protocol_always_allow(self, tool_name):
            """Session-scoped Always allow for one tool; no persisted sudo."""
            name = str(tool_name or "").strip()
            if not name:
                raise ValueError("always-allow requires a tool name")
            self.session_allowed_tools.add(name)
            self.console.emit_event({
                "type": "permission.always_allow",
                "name": name,
                "scope": "session",
            })
            self.emit_state()

        # -- startup -------------------------------------------------------

        def start_session(self):
            """Start a fresh session or restore explicitly; never prompt."""
            from .persistence import find_last_session_dir, resolve_session_dir
            if self.restore_session:
                target = resolve_session_dir(self.restore_session, self.cache_dir)
                if self._try_restore(target):
                    return
            elif self.load_last_session:
                try:
                    detected = find_last_session_dir(self.allowed_dir)
                except Exception as exc:
                    self.console.note(
                        f"Could not find the last session: {exc}", "warn")
                    detected = None
                if detected and self._try_restore(
                        resolve_session_dir(detected, self.cache_dir)):
                    return
            self.start_new_session()

        def show_resume_choice(self):  # never called, kept for safety
            return "new"

        # -- state snapshot ------------------------------------------------

        def state_snapshot(self):
            if getattr(self.args, "sudo", False):
                permission = "sudo"
            elif getattr(self.args, "ask_permission", False):
                permission = "ask"
            else:
                permission = "auto"
            plan_text = ""
            goal_text = ""
            manager = getattr(self, "plan_manager", None)
            if manager is not None and getattr(self, "plan_mode", False):
                try:
                    goal_text = manager.read_goal() or ""
                    plan_text = manager.read_plan() or ""
                except Exception:
                    goal_text, plan_text = "", ""
            todos = []
            store = getattr(self, "todo_store", None)
            if store is not None:
                todos = [dict(item) for item in getattr(store, "items", [])]
            tasks = []
            try:
                tasks = [dict(task) for task in self.background_tasks.list()]
            except Exception:
                tasks = []
            fraction = self._context_fraction()
            window = getattr(getattr(self, "compaction_budget", None),
                             "context_window", None)
            limit = getattr(getattr(self, "compaction_budget", None),
                            "token_limit", None)
            try:
                projected = self._projected_input_tokens()
            except Exception:
                projected = None
            try:
                breakdown, estimated_tokens = (
                    tokens_mod.reconciled_context_breakdown(
                        self.messages, projected or 0))
            except Exception:
                breakdown, estimated_tokens = {}, projected or 0
            return {
                "session_id": self.unique_id,
                "session_dir": self.session_dir,
                "cache_dir": self.cache_dir,
                "allowed_dir": self.allowed_dir,
                "model": self.model,
                "server_url": self.server_url,
                "restored": bool(self.restored_session),
                "permissions": permission,
                "full_file_access": bool(
                    getattr(self, "full_file_access", False)),
                "always_allowed_tools": sorted(
                    getattr(self, "session_allowed_tools", set())),
                "tool_provider_errors": list(
                    getattr(self, "tool_provider_errors", []) or []),
                "shell_enabled": bool(getattr(self.args, "enable_shell", False)),
                "auto_mode": bool(getattr(self.args, "auto_mode", False)),
                "subagents_enabled": bool(
                    getattr(self, "enable_subagents", False)),
                "skills_enabled": bool(getattr(self, "enable_skills", False)),
                "skills": self._skills_snapshot(),
                "background_enabled": bool(
                    getattr(self, "enable_background", False)),
                "dynamic_todo_tracking": bool(
                    getattr(self, "dynamic_todo_tracking", False)),
                "scratchpad": bool(getattr(self, "scratchpad", False)),
                "plan_mode": bool(getattr(self, "plan_mode", False)),
                "plan_strategy": getattr(self, "plan_strategy", None),
                "compaction_strategy": getattr(
                    self, "compaction_strategy", None),
                "verbose": bool(getattr(self.args, "verbose", False)),
                "display_mode": getattr(
                    self, "display_mode",
                    getattr(self.args, "display_mode", "normal")),
                "plan": plan_text,
                "goal": goal_text,
                "todos": todos,
                "background_tasks": tasks,
                "usage": dict(self.total_usage or {}),
                "segment_usage": dict(self.token_stats or {}),
                "context": {
                    "fraction": fraction,
                    "projected_tokens": projected,
                    "estimated_tokens": estimated_tokens,
                    "window": window,
                    "limit": limit,
                    "breakdown": breakdown,
                    # The figures above describe the full transcript, which is
                    # what compaction looks at. When prompt cutting is on, this
                    # is the request that was actually sent.
                    "prompt_cut": (self.prompt_cut_snapshot()
                                   if hasattr(self, "prompt_cut_snapshot")
                                   else None),
                },
                "busy": self.console.is_busy(),
                "paused": self.console.is_paused(),
            }

        def emit_state(self):
            self.console.emit_event({"type": "state",
                                     "state": self.state_snapshot()})

        # -- protocol commands ---------------------------------------------

        def _paused_command_loop(self):
            """Receive and apply commands while the current turn is paused.

            The agent main thread is blocked here at a safe boundary, so
            mutating commands such as settings.set can run safely. Read-only
            and mutating commands are handled in order until a resume command
            arrives (or the turn is cancelled).
            """
            self.console.emit_event({
                "type": "paused", "state": self.state_snapshot()})
            deferred = []
            try:
                while True:
                    try:
                        message = self.console.next_paused_message()
                    except KeyboardInterrupt:
                        raise TurnCancelled()
                    mtype = message.get("type")
                    if mtype == "eof":
                        raise TurnCancelled()
                    if mtype == "command":
                        command = str(message.get("command") or "")
                        cid = message.get("id")
                        if command == "resume":
                            self.console.clear_paused()
                            self.console.emit_event(
                                {"type": "result", "id": cid, "ok": True})
                            self.emit_state()
                            self.console.emit_event({
                                "type": "resumed",
                                "state": self.state_snapshot(),
                            })
                            return
                        if command == "pause":
                            self.console.emit_event({
                                "type": "result", "id": cid, "ok": True,
                                "state": "paused"})
                            continue
                        keep = self._handle_protocol_command(message)
                        if keep is False:
                            raise TurnCancelled()
                        continue
                    if mtype in ("prompt", "user_input"):
                        deferred.append(message)
                        continue
                    deferred.append(message)
            finally:
                for message in deferred:
                    self.console.defer_message(message)
                self.console.restore_deferred()

        def _handle_protocol_command(self, message):
            cid = message.get("id")
            command = str(message.get("command") or "")
            try:
                if command == "quit":
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True})
                    return False
                if command == "state":
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "state": self.state_snapshot()})
                    return True
                if command == "transcript.get":
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "messages": transcript_messages(self)})
                    return True
                if command == "settings.list":
                    rows = []
                    for row in self.settings.rows():
                        rows.append({
                            "number": row.get("number"),
                            "name": row.get("name"),
                            "value": row.get("value"),
                            "display": row.get("display"),
                            "is_default": row.get("is_default"),
                            "mutable": row.get("mutable"),
                            "cache": row.get("cache"),
                            "group": row.get("group"),
                            "kind": getattr(row.get("spec"), "kind", None),
                            "choices": list(getattr(row.get("spec"), "choices", ()) or ()),
                            "label": row.get("label") or row.get("name"),
                            "help": row.get("help") or "",
                            "choice_help": dict(row.get("choice_help") or {}),
                        })
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "settings": rows})
                    return True
                if command == "settings.set":
                    changes = message.get("changes")
                    if not isinstance(changes, dict):
                        changes = {message.get("name"): message.get("value")}
                    changes = {str(k): v for k, v in changes.items()
                               if k is not None}
                    ok = self._apply_settings(
                        changes, confirm_cache=False, announce=True)
                    self.emit_state()
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": bool(ok)})
                    return True
                if command == "sessions.list":
                    sessions = list_sessions(self.cache_dir, self.allowed_dir)
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "sessions": sessions})
                    return True
                if command == "plan.get":
                    state = self.state_snapshot()
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "plan": state.get("plan"),
                         "goal": state.get("goal")})
                    return True
                if command == "todo.get":
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "todos": self.state_snapshot().get("todos", [])})
                    return True
                if command == "background.list":
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "tasks": self.state_snapshot().get("background_tasks", [])})
                    return True
                if command == "context.get":
                    self._show_context()
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "context": self.state_snapshot().get("context")})
                    return True
                if command == "history.list":
                    rows = []
                    for i, record in enumerate(self.summary or []):
                        if not isinstance(record, dict):
                            continue
                        rows.append({
                            "turn": record.get("turn", i + 1),
                            "what": record.get("what", "?"),
                            "history_file": record.get("history_file", 0),
                            "index": record.get("index", 0),
                        })
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True,
                         "rows": rows})
                    return True
                if command == "reset":
                    self._do_reset(str(message.get("turn") or ""))
                    self.emit_state()
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True})
                    return True
                if command == "expand":
                    self.console.expand_tool(message.get("index", 1))
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True})
                    return True
                if command == "queue.list":
                    self.console.emit_event({
                        "type": "result", "id": cid, "ok": True,
                        "queued": [
                            {"id": str(m.get("id") or ""),
                             "text": str(m.get("text") or "")}
                            for m in self.console.queued_prompts()],
                    })
                    return True
                if command == "queue.cancel":
                    target = (message.get("prompt_id") or message.get("target")
                              or message.get("queue_id"))
                    cancelled = self.console.cancel_queued_prompt(target)
                    self.console.emit_event({
                        "type": "result", "id": cid, "ok": bool(cancelled),
                        "cancelled": bool(cancelled),
                        "queued": [
                            {"id": str(m.get("id") or ""),
                             "text": str(m.get("text") or "")}
                            for m in self.console.queued_prompts()],
                    })
                    return True
                if command == "queue.reorder":
                    ids = message.get("ids")
                    order = self.console.reorder_queued_prompts(
                        ids if isinstance(ids, list) else [])
                    self.console.emit_event({
                        "type": "result", "id": cid, "ok": True,
                        "ids": order,
                    })
                    return True
                if command == "ping":
                    self.console.emit_event(
                        {"type": "result", "id": cid, "ok": True})
                    return True
                if command in ("providers.list", "providers.set",
                               "providers.delete", "providers.default",
                               "providers.use"):
                    from . import providers as providers_mod
                    path = getattr(self.args, "providers_file", None)
                    if command == "providers.list":
                        self.console.emit_event({
                            "type": "result", "id": cid, "ok": True,
                            **providers_mod.state(path),
                        })
                        return True
                    if command == "providers.set":
                        payload = message.get("provider")
                        if not isinstance(payload, dict):
                            payload = {key: message.get(key)
                                       for key in ("id", "name", "base_url",
                                                   "model", "api_key",
                                                   "api_key_env",
                                                   "set_default",
                                                   "clear_api_key")
                                       if key in message}
                        result = providers_mod.upsert_provider(payload, path)
                        self.console.emit_event({
                            "type": "result", "id": cid, "ok": True,
                            **result,
                        })
                        return True
                    if command == "providers.delete":
                        result = providers_mod.delete_provider(
                            str(message.get("provider_id") or ""), path)
                        self.console.emit_event({
                            "type": "result", "id": cid, "ok": True,
                            **result,
                        })
                        return True
                    if command == "providers.default":
                        result = providers_mod.set_default_provider(
                            message.get("provider_id") or None, path)
                        self.console.emit_event({
                            "type": "result", "id": cid, "ok": True,
                            **result,
                        })
                        return True
                    # providers.use: apply provider URL/model/API key to session.
                    selected = providers_mod.resolve_provider(
                        message.get("provider_id") or message.get("provider"),
                        path)
                    changes = {}
                    if selected.get("base_url"):
                        changes["url"] = selected["base_url"]
                    if selected.get("model"):
                        changes["model"] = selected["model"]
                    if selected.get("api_key"):
                        changes["api-key"] = selected["api_key"]
                    ok = self._apply_settings(
                        changes, confirm_cache=False, announce=True) if changes else False
                    self.emit_state()
                    self.console.emit_event({
                        "type": "result", "id": cid, "ok": bool(ok),
                        "provider": providers_mod.public_provider(selected),
                    })
                    return True
                self.console.emit_event(
                    {"type": "result", "id": cid, "ok": False,
                     "error": f"unknown command {command!r}"})
            except TurnCancelled:
                pass
            except Exception as exc:  # noqa: BLE001 - report, don't kill loop
                self.console.emit_event(
                    {"type": "result", "id": cid, "ok": False,
                     "error": str(exc)})
            return True

        # -- cancellation-safe turn ---------------------------------------

        def _repair_after_cancel(self):
            """Close any dangling tool_calls so the transcript stays valid."""
            self._repair_dangling_tool_calls()

        def _run_turn_cancellable(self, text, message_id=None,
                                  skip_plan=False):
            from . import utils as utils_mod
            console = self.console
            console.reset_cancel()
            console.set_busy(True)
            console.emit_event({"type": "user.message", "content": text,
                                "id": message_id})
            console.emit_event({"type": "turn.start", "id": message_id})
            cancelled = False
            system_exit = None
            try:
                self._run_turn(text, skip_plan=skip_plan)
            except (TurnCancelled, KeyboardInterrupt, _Abort,
                    utils_mod.LLMCancelled):
                cancelled = True
            except SystemExit as exc:
                system_exit = exc
            finally:
                console.clear_pause_request()
                console.set_busy(False)
                self._runtime_pending_prompt = None
                try:
                    if self._repair_dangling_tool_calls():
                        if cancelled:
                            self.console.note(
                                "Turn cancelled; dangling tool calls were "
                                "closed with synthetic errors.", "warn")
                    elif cancelled:
                        self.console.note("Turn cancelled.", "warn")
                    try:
                        self._persist()
                        _write_session_info(self)
                    except Exception:
                        pass
                except KeyboardInterrupt:
                    pass
                self.console.emit_event({"type": "turn.end",
                                         "cancelled": cancelled})
                try:
                    self.emit_state()
                except KeyboardInterrupt:
                    pass
                except Exception:
                    pass
            if system_exit is not None:
                raise system_exit

        def _handle_slash(self, text):
            stripped = text.strip()
            if stripped.lower() in self.EXIT_COMMANDS:
                return "quit"
            try:
                self._handle_command(stripped)
            except (TurnCancelled, KeyboardInterrupt):
                self.console.note("Command cancelled.", "warn")
            except Exception as exc:  # noqa: BLE001
                self.console.emit_event({"type": "error",
                                         "message": str(exc)})
            try:
                self.emit_state()
            except Exception:
                pass
            return "handled"

        # -- main loop -----------------------------------------------------

        def run(self, initial_prompt=None):
            from . import __version__ as version
            console = self.console
            pending = initial_prompt
            try:
                self.start_session()
                _write_session_info(self)
                self.print_announcements()
                state = self.state_snapshot()
                console.emit_event({
                    "type": "ready",
                    "protocol": PROTOCOL_VERSION,
                    "version": version,
                    "session_id": self.unique_id,
                    "restored": bool(self.restored_session),
                    "state": state,
                    "transcript": transcript_messages(self),
                })
                while True:
                    if pending is not None:
                        text = pending
                        pending = None
                        keep = True
                        message_id = None
                    else:
                        try:
                            keep, text = console.read_command()
                        except KeyboardInterrupt:
                            continue
                        message_id = None
                    if not keep or text is None:
                        break
                    if not text.strip():
                        continue
                    if text.strip().startswith("/"):
                        stripped = text.strip()
                        if stripped.lower() == "/skip-plan" or stripped.lower().startswith("/skip-plan "):
                            prompt = stripped[len("/skip-plan"):].strip()
                            if not prompt:
                                console.emit_event({
                                    "type": "note", "level": "warn",
                                    "message": ("Usage: /skip-plan <prompt> "
                                                "(sends the prompt without "
                                                "generating or reviewing a plan)."),
                                })
                                continue
                            if not self.plan_mode:
                                console.emit_event({
                                    "type": "note", "level": "warn",
                                    "message": ("Plan mode is not enabled; "
                                                "sending the prompt normally."),
                                })
                            self._run_turn_cancellable(
                                prompt, skip_plan=True)
                            continue
                        outcome = self._handle_slash(text)
                        if outcome == "quit":
                            break
                        continue
                    self._run_turn_cancellable(text)
            except SystemExit:
                pass
            except KeyboardInterrupt:
                self.console.note("Interrupted; shutting down.", "warn")
            except Exception as exc:  # noqa: BLE001
                self.console.emit_event({"type": "error",
                                         "message": f"{type(exc).__name__}: {exc}"})
            finally:
                try:
                    self.background_tasks.shutdown()
                except Exception:
                    pass
                try:
                    self.shutdown(farewell=True)
                except Exception as exc:  # noqa: BLE001
                    self.console.emit_event({"type": "error",
                                             "message": str(exc)})
                self.console.emit_event({"type": "shutdown"})
            return 0

    return ProtocolSession(args, console)


def run_protocol(args):
    """Entry point used by ``mini-code --protocol``."""
    console = ProtocolConsole()
    session = _make_session(args, console)
    return session.run(initial_prompt=getattr(args, "prompt", None))


def run_list_sessions(args):
    payload = {
        "protocol": PROTOCOL_VERSION,
        "sessions": list_sessions(
            getattr(args, "cache_dir", None),
            getattr(args, "allowed_dir", "."),
        ),
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()
    return 0
