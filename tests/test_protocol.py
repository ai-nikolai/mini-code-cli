"""Tests for the headless NDJSON protocol mode, streaming and tool providers."""
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mini_code_cli import tool_registry, utils


class _MockLLM:
    """A tiny OpenAI-compatible server that streams scripted responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                body = json.dumps({"data": [{"id": "mock-model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                with outer.lock:
                    outer.requests.append(payload)
                    index = min(len(outer.requests) - 1,
                                len(outer.responses) - 1)
                    scripted = outer.responses[index]
                if callable(scripted):
                    scripted(self, payload)
                    return
                self._stream(scripted)

            def _stream(self, scripted):
                if scripted.get("kind") == "tool_call":
                    chunks = [
                        {"choices": [{"delta": {"tool_calls": [{
                            "index": 0,
                            "id": scripted.get("call_id", "call-1"),
                            "type": "function",
                            "function": {
                                "name": scripted["name"],
                                "arguments": scripted["arguments"],
                            },
                        }]}, "finish_reason": None}]},
                        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                        {"usage": {"prompt_tokens": 10, "completion_tokens": 3,
                                   "total_tokens": 13}, "choices": []},
                    ]
                else:
                    text = scripted.get("text", "")
                    chunks = []
                    for piece in (text[: max(1, len(text) // 2)],
                                  text[max(1, len(text) // 2):]):
                        if piece:
                            chunks.append({"choices": [{
                                "delta": {"content": piece},
                                "finish_reason": None}]})
                    chunks.append({"choices": [{"delta": {},
                                                "finish_reason": "stop"}]})
                    chunks.append({"usage": {
                        "prompt_tokens": 7, "completion_tokens": 4,
                        "total_tokens": 11}, "choices": []})
                if scripted.get("reasoning"):
                    chunks.insert(0, {"choices": [{"delta": {
                        "reasoning_content": scripted["reasoning"]},
                        "finish_reason": None}]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(
                        ("data: " + json.dumps(chunk) + "\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ProtocolProcess:
    """Drive ``python -m mini_code_cli --protocol`` over pipes."""

    def __init__(self, base_url, workdir, extra_args=()):
        self.cache = os.path.join(workdir, "cache")
        cmd = [
            sys.executable, "-m", "mini_code_cli", "--protocol",
            "--no-settings", "--model", "mock-model",
            "--url", base_url,
            "--allowed-dir", workdir, "--cache-dir", self.cache,
            *extra_args,
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.events = []
        self._lines = queue.Queue()
        self._reader = threading.Thread(target=self._pump_stdout, daemon=True)
        self._reader.start()

    def _pump_stdout(self):
        try:
            for line in self.proc.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)

    def send(self, payload):
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def read_until(self, predicate, timeout=12.0):
        collected = []
        end = time.time() + timeout
        while True:
            remaining = end - time.time()
            if remaining <= 0:
                break
            try:
                line = self._lines.get(timeout=min(0.2, remaining))
            except queue.Empty:
                if self.proc.poll() is not None and self._lines.empty():
                    break
                continue
            if line is None:
                break
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            collected.append(event)
            self.events.append(event)
            if predicate(event):
                return collected
        raise AssertionError(
            f"timed out waiting for protocol event; saw "
            f"{[e.get('type') for e in collected]}")

    def close(self):
        try:
            if self.proc.poll() is None:
                self.send({"type": "command", "id": "q", "command": "quit"})
                self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        try:
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc.stderr.close()
        except Exception:
            pass


class ProtocolModeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mini-protocol-test-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_streaming_prompt_events_and_usage(self):
        llm = _MockLLM([{"text": "Hello there", "reasoning": "think"}])
        proc = ProtocolProcess(llm.url, self.tmp)
        try:
            ready = proc.read_until(lambda e: e.get("type") == "ready")
            self.assertEqual(ready[-1]["protocol"], 1)
            self.assertTrue(ready[-1]["session_id"])
            self.assertEqual(ready[-1]["transcript"], [])
            proc.send({"type": "prompt", "id": "u1", "text": "hi"})
            events = proc.read_until(lambda e: e.get("type") == "turn.end")
            types = [e["type"] for e in events]
            self.assertIn("user.message", types)
            self.assertIn("assistant.delta", types)
            self.assertIn("reasoning.delta", types)
            self.assertIn("assistant.message", types)
            deltas = "".join(e["text"] for e in events
                             if e["type"] == "assistant.delta")
            self.assertEqual(deltas, "Hello there")
            final = [e for e in events if e["type"] == "assistant.message"]
            self.assertEqual(final[-1]["content"], "Hello there")
            self.assertEqual(final[-1].get("reasoning_content"), "think")
            usage = [e for e in events if e["type"] == "usage"][-1]
            self.assertEqual(usage["usage"]["total_tokens"], 11)
            # Wait for the trailing state event.
            state = proc.read_until(lambda e: e.get("type") == "state")[-1]
            self.assertEqual(state["state"]["usage"]["total_tokens"], 11)
            context = state["state"]["context"]
            self.assertIn("breakdown", context)
            self.assertIn("system prompt", context["breakdown"])
            self.assertGreater(context["breakdown"]["system prompt"], 0)
            self.assertGreater(context["estimated_tokens"], 0)
            # The request was streamed and carried the system prompt/tools.
            self.assertTrue(llm.requests[0].get("stream"))
            self.assertTrue(llm.requests[0].get("tools"))
            # Session metadata is written for frontends to restore workdir.
            info_path = os.path.join(
                state["state"]["session_dir"], "session_info.json")
            self.assertTrue(os.path.isfile(info_path))
            listing = subprocess.run(
                [sys.executable, "-m", "mini_code_cli", "--list-sessions",
                 "--cache-dir", "/nonexistent", "--allowed-dir", self.tmp],
                capture_output=True, text=True,
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.assertEqual(listing.returncode, 0)
            self.assertEqual(json.loads(listing.stdout)["sessions"], [])
        finally:
            proc.close()
            llm.close()

    def test_reasoning_only_tool_step_emits_previous_thoughts(self):
        target = os.path.join(self.tmp, "thought.txt")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write("hello\n")
        llm = _MockLLM([
            {"kind": "tool_call", "call_id": "c1", "name": "read_file",
             "arguments": json.dumps({"file_path": target}),
             "reasoning": "pre-tool thought"},
            {"text": "done", "reasoning": "final thought"},
        ])
        proc = ProtocolProcess(llm.url, self.tmp,
                               extra_args=["--auto-mode"])
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u1", "text": "read it"})
            events = proc.read_until(lambda e: e.get("type") == "turn.end")
            assistant = [e for e in events
                         if e.get("type") == "assistant.message"]
            self.assertTrue(any(
                e.get("content") == ""
                and e.get("reasoning_content") == "pre-tool thought"
                for e in assistant))
            self.assertEqual(assistant[-1].get("content"), "done")
            self.assertEqual(assistant[-1].get("reasoning_content"),
                             "final thought")
        finally:
            proc.close()
            llm.close()

    def test_state_lists_available_skills_when_enabled(self):
        skill_dir = os.path.join(self.tmp, ".mini", "demo")
        os.makedirs(skill_dir)
        with open(os.path.join(skill_dir, "skill.md"), "w",
                  encoding="utf-8") as handle:
            handle.write("# Demo Skill\n\nSummary: Does demo things.\n")
        with open(os.path.join(skill_dir, "helper.py"), "w",
                  encoding="utf-8") as handle:
            handle.write("print('ok')\n")
        llm = _MockLLM([{"text": "ok"}])
        proc = ProtocolProcess(llm.url, self.tmp,
                               extra_args=["--skills", "--auto-mode"])
        try:
            ready = proc.read_until(lambda e: e.get("type") == "ready")[-1]
            self.assertTrue(ready["state"]["skills_enabled"])
            self.assertEqual(ready["state"]["skills"], [{
                "name": "demo",
                "title": "Demo Skill",
                "description": "Does demo things.",
                "scripts": ["helper"],
            }])
            proc.send({"type": "command", "id": "sk",
                       "command": "state"})
            result = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "sk")[-1]
            self.assertEqual(result["state"]["skills"][0]["name"], "demo")
        finally:
            proc.close()
            llm.close()

    def test_permission_request_allow_tool_events_and_external_tool(self):
        target = os.path.join(self.tmp, "created.txt")
        tools_dir = os.path.join(self.tmp, "tools")
        os.makedirs(tools_dir)
        with open(os.path.join(tools_dir, "mail.py"), "w",
                  encoding="utf-8") as handle:
            handle.write(
                "import os\n"
                "def send_mail(to, subject=''):\n"
                "    return 'sent to ' + str(to) + ' ' + str(subject)\n"
                "TOOLS = {'send_mail': {\n"
                "    'handler': send_mail,\n"
                "    'description': 'Send mail (test).',\n"
                "    'parameters': {'type': 'object', 'properties': {\n"
                "        'to': {'type': 'string'}, 'subject': {'type': 'string'}},\n"
                "        'required': ['to']},\n"
                "    'requires_permission': True,\n"
                "}}\n")
        llm = _MockLLM([
            {"kind": "tool_call", "call_id": "call-1", "name": "write_file",
             "arguments": json.dumps({"file_path": target,
                                      "content": "hello"})},
            {"kind": "tool_call", "call_id": "call-2", "name": "send_mail",
             "arguments": json.dumps({"to": "a@example.com",
                                      "subject": "hi"})},
            {"text": "all done"},
        ])
        proc = ProtocolProcess(llm.url, self.tmp,
                               extra_args=["--ask-permission", "--auto-mode",
                                           "--tools-dir", tools_dir])
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u1", "text": "do things"})
            events = proc.read_until(
                lambda e: e.get("type") == "permission.request")
            perm = events[-1]
            self.assertEqual(perm["name"], "write_file")
            self.assertEqual(perm["params"]["file_path"], target)
            # External provider schema is advertised to the model.
            tool_names = [
                tool["function"]["name"]
                for tool in llm.requests[0]["tools"]
            ]
            self.assertIn("send_mail", tool_names)
            proc.send({"type": "response", "id": perm["id"], "value": True})
            events = proc.read_until(
                lambda e: e.get("type") == "permission.request")
            perm2 = events[-1]
            self.assertEqual(perm2["name"], "send_mail")
            proc.send({"type": "response", "id": perm2["id"], "value": False})
            # Deny the first? No - first was allowed; second denied and the
            # turn ends with the final assistant text.
            events = proc.read_until(lambda e: e.get("type") == "turn.end")
            all_events = proc.events
            ends = [e for e in all_events if e["type"] == "tool.end"]
            self.assertTrue(any(e["call_id"] == "call-1" and e["ok"]
                                for e in ends))
            self.assertTrue(any(e["call_id"] == "call-2"
                                and "User denied" in e["result"]
                                for e in ends))
            with open(target, "r", encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "hello")
            finals = [e for e in all_events
                      if e["type"] == "assistant.message"]
            self.assertTrue(any(e["content"] == "all done" for e in finals))
        finally:
            proc.close()
            llm.close()

    def test_always_allow_updates_settings_and_suppresses_later_prompts(self):
        first = os.path.join(self.tmp, "first.txt")
        second = os.path.join(self.tmp, "second.txt")
        llm = _MockLLM([
            {"kind": "tool_call", "call_id": "call-1", "name": "write_file",
             "arguments": json.dumps({"file_path": first,
                                      "content": "one"})},
            {"kind": "tool_call", "call_id": "call-2", "name": "write_file",
             "arguments": json.dumps({"file_path": second,
                                      "content": "two"})},
            {"text": "all done"},
        ])
        proc = ProtocolProcess(
            llm.url, self.tmp,
            extra_args=["--ask-permission", "--auto-mode"])
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u1", "text": "do both"})
            events = proc.read_until(
                lambda e: e.get("type") == "permission.request")
            perm = events[-1]
            proc.send({"type": "response", "id": perm["id"],
                       "value": "always"})
            events = proc.read_until(lambda e: e.get("type") == "turn.end")
            permission_events = [e for e in proc.events
                                 if e["type"] == "permission.request"]
            self.assertEqual(len(permission_events), 1)
            for path, text in ((first, "one"), (second, "two")):
                with open(path, "r", encoding="utf-8") as handle:
                    self.assertEqual(handle.read(), text)
            state = [e for e in proc.events if e["type"] == "state"][-1]
            # Always allow is session-scoped per tool; it must not persist sudo.
            self.assertEqual(state["state"]["permissions"], "ask")
            self.assertIn("write_file", state["state"]["always_allowed_tools"])
            self.assertTrue(any(
                e["type"] == "permission.always_allow"
                and e["name"] == "write_file" and e["scope"] == "session"
                for e in proc.events))
            proc.send({"type": "command", "id": "s1",
                       "command": "settings.list"})
            result = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "s1")[-1]
            rows = {row["name"]: row["value"] for row in result["settings"]}
            self.assertEqual(rows["sudo"], "off")
            self.assertEqual(rows["ask-permission"], "on")
        finally:
            proc.close()
            llm.close()

    def test_sudo_still_asks_for_git_commands(self):
        llm = _MockLLM([
            {"kind": "tool_call", "call_id": "call-1",
             "name": "run_shell_command",
             "arguments": json.dumps({"command": "git --version"})},
            {"text": "done"},
        ])
        proc = ProtocolProcess(
            llm.url, self.tmp,
            extra_args=["--enable-shell", "--sudo", "--auto-mode"])
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u1", "text": "git version"})
            events = proc.read_until(
                lambda e: e.get("type") == "permission.request")
            perm = events[-1]
            self.assertEqual(perm.get("shell_cmd"), "git --version")
            proc.send({"type": "response", "id": perm["id"],
                       "value": "allow"})
            events = proc.read_until(lambda e: e.get("type") == "turn.end")
            self.assertEqual(
                len([e for e in proc.events
                     if e.get("type") == "permission.request"]), 1)
            self.assertTrue(any(
                e.get("type") == "tool.end" and e.get("name") == "run_shell_command"
                and e.get("ok") for e in events))
        finally:
            proc.close()
            llm.close()

    def test_provider_protocol_commands(self):
        llm = _MockLLM([{"text": "ok"}])
        providers_file = os.path.join(self.tmp, "providers.json")
        proc = ProtocolProcess(
            llm.url, self.tmp,
            extra_args=["--providers-file", providers_file])
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "command", "id": "p1",
                       "command": "providers.set",
                       "provider": {"name": "Mock Provider",
                                    "base_url": llm.url,
                                    "model": "mock-model",
                                    "set_default": True}})
            result = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "p1")[-1]
            self.assertTrue(result["ok"])
            provider_id = result["provider"]["id"]
            self.assertEqual(result["default_provider"], provider_id)
            self.assertNotIn("mock-secret", json.dumps(result))
            proc.send({"type": "command", "id": "p2",
                       "command": "providers.use", "provider_id": provider_id})
            used = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "p2")[-1]
            self.assertTrue(used["ok"])
            proc.send({"type": "command", "id": "p3",
                       "command": "providers.list"})
            listing = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "p3")[-1]
            self.assertEqual([item["id"] for item in listing["providers"]],
                             [provider_id])
        finally:
            proc.close()
            llm.close()

    def test_read_only_commands_respond_while_turn_is_busy(self):
        release = threading.Event()
        started = threading.Event()

        def slow(handler, payload):
            started.set()
            release.wait(10)
            handler._stream({"text": "slow done"})

        llm = _MockLLM([slow])
        proc = ProtocolProcess(llm.url, self.tmp)
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u1",
                       "text": "slow prompt"})
            proc.read_until(lambda e: e.get("type") == "turn.start")
            self.assertTrue(started.wait(5))
            proc.send({"type": "command", "id": "s1",
                       "command": "settings.list"})
            result = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "s1", timeout=3.0)[-1]
            self.assertTrue(result["ok"])
            names = {row["name"] for row in result["settings"]}
            self.assertIn("display-mode", names)
            proc.send({"type": "command", "id": "st1",
                       "command": "state"})
            state_result = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "st1", timeout=3.0)[-1]
            self.assertTrue(state_result["ok"])
            self.assertTrue(state_result["state"]["busy"])
        finally:
            release.set()
            proc.close()
            llm.close()

    def test_pause_applies_settings_and_resumes_turn(self):
        target = os.path.join(self.tmp, "data.txt")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write("hello\n")
        llm = _MockLLM([
            {"kind": "tool_call", "call_id": "c1", "name": "read_file",
             "arguments": json.dumps({"file_path": target})},
            {"text": "after resume"},
        ])
        proc = ProtocolProcess(llm.url, self.tmp,
                               extra_args=["--auto-mode"])
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u1",
                       "text": "read the file"})
            proc.read_until(lambda e: e.get("type") == "turn.start")
            proc.send({"type": "command", "id": "pz",
                       "command": "pause"})
            pause_result = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "pz", timeout=5.0)[-1]
            self.assertTrue(pause_result["ok"])
            paused = proc.read_until(
                lambda e: e.get("type") == "paused", timeout=8.0)[-1]
            self.assertTrue(paused["state"]["paused"])
            proc.send({"type": "command", "id": "s1",
                       "command": "settings.list"})
            listed = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "s1", timeout=3.0)[-1]
            self.assertTrue(listed["ok"])
            proc.send({"type": "command", "id": "s2",
                       "command": "settings.set",
                       "changes": {"display-mode": "collapsed"}})
            saved = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "s2", timeout=3.0)[-1]
            self.assertTrue(saved["ok"])
            self.assertTrue(any(
                e.get("type") == "state"
                and e.get("state", {}).get("display_mode") == "collapsed"
                for e in proc.events))
            proc.send({"type": "command", "id": "r1",
                       "command": "resume"})
            resumed = proc.read_until(
                lambda e: e.get("type") == "result"
                and e.get("id") == "r1", timeout=5.0)[-1]
            self.assertTrue(resumed["ok"])
            proc.read_until(lambda e: e.get("type") == "resumed", timeout=3.0)
            proc.read_until(lambda e: e.get("type") == "turn.end",
                            timeout=8.0)
            self.assertTrue(any(
                e.get("type") == "state"
                and e.get("state", {}).get("display_mode") == "collapsed"
                and not e.get("state", {}).get("paused", False)
                for e in proc.events))
        finally:
            proc.close()
            llm.close()

    def test_strict_permission_responses(self):
        target = os.path.join(self.tmp, "denied.txt")
        llm = _MockLLM([
            {"kind": "tool_call", "call_id": "call-1", "name": "write_file",
             "arguments": json.dumps({"file_path": target,
                                      "content": "no"})},
            {"text": "done"},
        ])
        proc = ProtocolProcess(
            llm.url, self.tmp,
            extra_args=["--ask-permission", "--auto-mode"])
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u1", "text": "do it"})
            perm = proc.read_until(
                lambda e: e.get("type") == "permission.request")[-1]
            # Non-boolean/non-enum values must be rejected, not coerced truthy.
            proc.send({"type": "response", "id": perm["id"], "value": 1})
            proc.read_until(lambda e: e.get("type") == "turn.end")
            self.assertFalse(os.path.exists(target))
            self.assertTrue(any(
                e.get("type") == "note" and "invalid permission response" in
                str(e.get("message"))
                for e in proc.events))
        finally:
            proc.close()
            llm.close()

    def test_skip_plan_emits_turn_lifecycle(self):
        llm = _MockLLM([{"text": "done"}])
        proc = ProtocolProcess(
            llm.url, self.tmp, extra_args=["--plan"])
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u2",
                       "text": "/skip-plan quick answer"})
            events = proc.read_until(lambda e: e.get("type") == "turn.end")
            types = [e["type"] for e in events]
            self.assertIn("user.message", types)
            self.assertIn("turn.start", types)
            self.assertTrue(any(
                e.get("type") == "assistant.message"
                and e.get("content") == "done" for e in events))
            self.assertEqual(len(llm.requests), 1)
            state = proc.read_until(lambda e: e.get("type") == "state")[-1]
            self.assertFalse(state["state"]["busy"])
        finally:
            proc.close()
            llm.close()

    def test_tool_registry_rejects_duplicate_names_and_shadowing(self):
        import argparse
        registry = tool_registry.ToolRegistry()
        registry.register("a", lambda: 1)
        with self.assertRaises(ValueError):
            registry.register("a", lambda: 2)
        registry.add_functions(
            {"b": {"function": lambda: 3, "description": "B",
                   "requires_permission": True, "custom": "keep"}})
        tools, _schemas = registry.materialize()
        self.assertEqual(tools["b"]["description"], "B")
        self.assertTrue(tools["b"]["requires_permission"])
        self.assertEqual(tools["b"]["custom"], "keep")
        tools_dir = os.path.join(self.tmp, "tools")
        os.makedirs(tools_dir)
        with open(os.path.join(tools_dir, "bad.py"), "w",
                  encoding="utf-8") as handle:
            handle.write(
                "def f(): return 'replaced'\n"
                "TOOLS = {'read_file': {'handler': f}}\n")
        real = tool_registry.ToolRegistry()
        original = lambda **kwargs: "original"
        real.register("read_file", original, source="builtin")
        errors = tool_registry.load_external_tools(
            real, argparse.Namespace(tools_dir=tools_dir))
        self.assertTrue(errors)
        self.assertIs(real._tools["read_file"]["function"], original)

    def test_cancel_in_flight_stream_and_continue(self):
        release = threading.Event()

        def slow(handler, payload):
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.end_headers()
            try:
                handler.wfile.write(
                    b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n')
                handler.wfile.flush()
                release.wait(8)
            except Exception:
                pass

        llm = _MockLLM([
            slow,
            {"text": "second reply"},
        ])
        proc = ProtocolProcess(llm.url, self.tmp)
        try:
            proc.read_until(lambda e: e.get("type") == "ready")
            proc.send({"type": "prompt", "id": "u1", "text": "slow"})
            proc.read_until(lambda e: e.get("type") == "assistant.delta")
            started = time.time()
            proc.send({"type": "cancel", "id": "c1"})
            events = proc.read_until(lambda e: e.get("type") == "turn.end",
                                     timeout=5)
            self.assertLess(time.time() - started, 3.0)
            self.assertTrue(events[-1]["cancelled"])
            release.set()
            proc.send({"type": "prompt", "id": "u2", "text": "next"})
            events = proc.read_until(lambda e: e.get("type") == "turn.end",
                                     timeout=8)
            self.assertFalse(events[-1]["cancelled"])
            self.assertTrue(any(e.get("type") == "assistant.message"
                                and e.get("content") == "second reply"
                                for e in events))
            # The session is still healthy and persisted.
            state = proc.read_until(lambda e: e.get("type") == "state")[-1]
            self.assertFalse(state["state"]["busy"])
        finally:
            release.set()
            proc.close()
            llm.close()

    def test_slow_stream_gaps_do_not_break_cancel_polling(self):
        # A stalled SSE stream used to turn the socket unreadable after a
        # short poll timeout ("cannot read from timed out object").
        class Slow(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in ("slow", " but ", "fine"):
                    time.sleep(0.4)
                    self.wfile.write(
                        ("data: " + json.dumps({"choices": [{"delta": {
                            "content": piece}}]}) + "\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        deltas = []
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
            response, parsed = utils._stream_chat_completion(
                url, {"Content-Type": "application/json"}, {"messages": []},
                10, lambda kind, text: deltas.append(text),
                cancel_check=lambda: False)
            self.assertIsNone(response)
            self.assertEqual(parsed[0], "slow but fine")
            self.assertEqual(deltas, ["slow", " but ", "fine"])
        finally:
            server.shutdown()
            server.server_close()

    def test_streaming_falls_back_when_server_ignores_stream(self):
        # Directly exercise call_openai_server against a non-stream JSON reply.
        llm = _MockLLM([{"text": "ignored"}])
        try:
            # Mock always streams here; use a server that answers JSON instead.
            class Plain(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    return

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", 0))
                    self.rfile.read(length)
                    body = json.dumps({
                        "choices": [{"message": {"content": "plain"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1,
                                  "total_tokens": 3},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            server = ThreadingHTTPServer(("127.0.0.1", 0), Plain)
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            deltas = []
            result = utils.call_openai_server(
                [{"role": "user", "content": "hi"}],
                model="m", server_url=f"http://127.0.0.1:{server.server_address[1]}",
                stream_callback=lambda kind, text: deltas.append((kind, text)))
            server.shutdown()
            server.server_close()
            self.assertEqual(result[0], "plain")
            self.assertEqual(result[2]["total_tokens"], 3)
        finally:
            llm.close()


class ToolRegistryTest(unittest.TestCase):
    def test_file_provider_registers_callable_and_mapping(self):
        tmp = tempfile.mkdtemp(prefix="mini-tools-test-")
        try:
            path = os.path.join(tmp, "extra.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(
                    "def hello(name='world'):\n"
                    "    '''Say hello.'''\n"
                    "    return 'hello ' + name\n"
                    "def register(registry):\n"
                    "    registry.register('hello', hello)\n"
                    "TOOLS = {'ping': lambda: 'pong'}\n")
            provider = tool_registry.FileToolProvider(path)
            registry = tool_registry.ToolRegistry()
            provider.register(registry)
            self.assertEqual(provider.errors, [])
            names = {tool["function"]["name"]
                     for tool in registry.schemas()}
            self.assertTrue({"hello", "ping"}.issubset(names))
            tools_dict, schemas = registry.materialize(
                allowed_tools=["hello"])
            self.assertEqual(list(tools_dict), ["hello"])
            self.assertEqual(tools_dict["hello"]["function"]("you"),
                             "hello you")
            self.assertEqual(schemas[0]["function"]["description"],
                             "Say hello.")
            # Broken providers are isolated and reported.
            bad = os.path.join(tmp, "broken.py")
            with open(bad, "w", encoding="utf-8") as handle:
                handle.write("raise RuntimeError('boom')\n")
            broken = tool_registry.FileToolProvider(bad)
            broken.register(registry)
            self.assertEqual(len(broken.errors), 1)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
