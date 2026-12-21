"""Tests for the session event log and the training-data exporter."""
import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from mini_code_cli import (event_log, persistence, prompt_cut, training, ui,
                           utils)
from mini_code_cli.agent_loop import AgentSession, maybe_compact


USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
         "finish_reason": "stop"}


def make_args(allowed_dir, cache_dir, plan=False, api_key=None):
    return argparse.Namespace(
        url="http://0.0.0.0:30000",
        max_tokens=None,
        temperature=1.0,
        model="test-model",
        api_key=api_key,
        cache_dir=cache_dir,
        restore_session=None,
        load_last_session=False,
        system_prompt=None,
        auto_mode=True,
        agent_md=None,
        prompt=None,
        ask_permission=False,
        sudo=False,
        allowed_dir=allowed_dir,
        enable_shell=False,
        enable_subagents=False,
        skills=False,
        llm_timeout=30,
        tool_timeout=30,
        max_context_tokens=None,
        plan=plan,
        plan_strategy=None,
        verbose=False,
    )


def silent_console():
    return ui.Console(stream=io.StringIO(), color=False, unicode=False,
                      verbose=False)


class StubLLM:
    def __init__(self, queue):
        self.queue = list(queue)
        self.calls = []

    def __call__(self, messages, *args, **kwargs):
        self.calls.append(list(messages))
        item = self.queue.pop(0)
        return item


class EventLogUnitTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_events_and_blobs_round_trip(self):
        log = event_log.EventLog(self.directory)
        log.emit("session_start", model="m")
        log.emit("custom", value=42)
        blob = {"role": "user", "content": "hello"}
        digest = log.record_message(blob)
        self.assertEqual(digest, event_log.digest_json(blob))
        # Deduplicated: same content -> same path and no duplicate files.
        self.assertEqual(log.record_message(blob), digest)
        files = os.listdir(os.path.join(self.directory,
                                       event_log.BLOB_DIRNAME))
        self.assertEqual(files, [digest + ".json"])
        events = event_log.load_events(self.directory)
        self.assertEqual([e["type"] for e in events],
                         ["session_start", "custom"])
        self.assertEqual([e["seq"] for e in events], [1, 2])
        self.assertEqual(event_log.load_blob(self.directory, digest), blob)
        # A new EventLog on the same session continues the sequence.
        again = event_log.EventLog(self.directory)
        again.emit("after_restart")
        events = event_log.load_events(self.directory)
        self.assertEqual(events[-1]["seq"], 3)


def _write_events_raw(directory, text):
    with open(os.path.join(directory, event_log.EVENT_LOG_FILENAME), "w",
              encoding="utf-8") as handle:
        handle.write(text)


class EventLogReviewTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def test_redaction_reserved_fields_mode_and_newline_recovery(self):
        os.environ["MINI_TEST_SECRET_TOKEN"] = "env-token-123456789"
        try:
            log = event_log.EventLog(
                self.directory, secrets=["sk-active-secret-123456"])
            log.emit(
                "custom", type="overridden", seq=999, ts=1.0,
                note="auth Bearer abcdefgh and "
                     "https://user:pass@example.com/x?token=secret",
                server_url="https://user:pass@example.com/v1?api_key=leak",
                nested={"text": "key sk-active-secret-123456 "
                                "env-token-123456789"})
            blob = log.record_message({
                "role": "user",
                "content": "sk-active-secret-123456 env-token-123456789 "
                           "https://u:p@host/path?token=abc",
            })
            with open(os.path.join(self.directory,
                                   event_log.EVENT_LOG_FILENAME),
                      encoding="utf-8") as handle:
                raw = handle.read()
            for leaked in ("sk-active-secret-123456", "env-token-123456789",
                           "user:pass", "token=secret", "api_key=leak",
                           "abcdefgh"):
                self.assertNotIn(leaked, raw)
            events = event_log.load_events(self.directory)
            event = events[-1]
            self.assertEqual(event["type"], "custom")
            self.assertEqual(event["seq"], 1)
            stored_blob = event_log.load_blob(self.directory, blob)
            self.assertNotIn("sk-active-secret", json.dumps(stored_blob))
            self.assertNotIn("token=abc", json.dumps(stored_blob))
            mode = os.stat(os.path.join(
                self.directory, event_log.EVENT_LOG_FILENAME)).st_mode & 0o777
            self.assertEqual(mode, 0o600)
            # Truncated final line gets a newline before the next event.
            _write_events_raw(self.directory, '{"type": "broken"')
            again = event_log.EventLog(self.directory)
            again.emit("after")
            with open(os.path.join(self.directory,
                                   event_log.EVENT_LOG_FILENAME),
                      encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0], '{"type": "broken"')
            self.assertEqual(json.loads(lines[1])["type"], "after")
            self.assertEqual(json.loads(lines[1])["seq"], 1)
        finally:
            os.environ.pop("MINI_TEST_SECRET_TOKEN", None)

    def test_blob_write_failure_returns_none(self):
        log = event_log.EventLog(self.directory)
        with mock.patch("mini_code_cli.event_log.os.makedirs",
                        side_effect=OSError("disk full")):
            self.assertIsNone(log.put_blob({"role": "user", "content": "x"}))
        self.assertIn("disk full", log.last_error or "")


class SessionEventLogTest(unittest.TestCase):
    def setUp(self):
        self.workdir = tempfile.mkdtemp()
        self.cache_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.workdir, ignore_errors=True)
        shutil.rmtree(self.cache_dir, ignore_errors=True)

    def test_loop_logs_exact_requests_responses_tools_and_export(self):
        target = os.path.join(self.workdir, "fruit.txt")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write("apple\nbanana\napple\n")
        tool = {"id": "call-1", "function": {
            "name": "read_file",
            "arguments": json.dumps({"file_path": target})}}
        usage_tool = dict(USAGE, finish_reason="tool_calls")
        stub = StubLLM([
            ("Let me read it.", [tool], usage_tool, "I should read fruit.txt"),
            ("There are two apples.", [], USAGE, None),
        ])
        args = make_args(self.workdir, self.cache_dir,
                         api_key="sk-secret-test-value")
        session = AgentSession(args, console=silent_console())
        with mock.patch.object(utils, "call_openai_server", new=stub), \
                mock.patch.object(utils, "determine_vllm_model",
                                  return_value=None), \
                mock.patch.object(AgentSession, "_read_user_line",
                                  return_value=None):
            session.run(initial_prompt="How many apples are in fruit.txt?")
        session_dir = session.session_dir
        events_path = os.path.join(session_dir, "events.jsonl")
        self.assertTrue(os.path.isfile(events_path))
        with open(events_path, "r", encoding="utf-8") as handle:
            raw_log = handle.read()
        self.assertNotIn("sk-secret-test-value", raw_log)
        events = event_log.load_events(session_dir)
        types = [event["type"] for event in events]
        self.assertIn("session_start", types)
        self.assertEqual(types.count("llm_request"), 2)
        self.assertEqual(types.count("llm_response"), 2)
        self.assertIn("tool_call", types)
        self.assertIn("tool_result", types)
        self.assertEqual(types[-1], "session_end")
        start = next(e for e in events if e["type"] == "session_start")
        self.assertTrue(start["settings"]["api_key_present"])
        self.assertNotIn("api_key", start["settings"])
        self.assertIn("read_file", start["tool_names"])
        # The first request contains the exact prompt and tool schema blob.
        requests = [e for e in events if e["type"] == "llm_request"]
        self.assertEqual(requests[0]["purpose"], "main")
        self.assertEqual(requests[0]["message_count"], 2)
        messages = event_log.load_request_messages(session_dir, requests[0])
        self.assertEqual(messages[-1]["role"], "user")
        tools_blob = event_log.load_blob(session_dir,
                                         requests[0]["tools_sha256"])
        self.assertTrue(any((t.get("function") or {}).get("name") == "read_file"
                            for t in tools_blob))
        responses = [e for e in events if e["type"] == "llm_response"]
        self.assertEqual(responses[0]["reasoning_content"],
                         "I should read fruit.txt")
        self.assertTrue(responses[0]["tool_calls"])
        # Assistant message provenance carries the request id.
        assistant_events = [
            e for e in events
            if e["type"] == "message" and e["source"] == "assistant"]
        self.assertEqual(len(assistant_events), 2)
        self.assertEqual(assistant_events[0]["request_id"],
                         requests[0]["request_id"])
        # Export exact-request training data.
        out = os.path.join(self.workdir, "train.jsonl")
        summary = training.export_session(session_dir, out, mode="exact")
        self.assertEqual(summary["mode"], "exact")
        self.assertEqual(summary["examples"], 2)
        with open(out, "r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(len(records), 2)
        first = records[0]
        self.assertEqual(first["messages"][-1]["role"], "assistant")
        self.assertEqual(first["messages"][-1]["tool_calls"],
                         [tool])
        self.assertEqual(first["messages"][-1]["reasoning_content"],
                         "I should read fruit.txt")
        self.assertIn("tools", first)
        self.assertEqual(first["metadata"]["purpose"], "main")
        self.assertEqual(first["metadata"]["model"], "test-model")
        self.assertNotIn("sk-secret-test-value", json.dumps(records))
        # Second request saw the tool result and produced the final answer.
        second_messages = records[1]["messages"]
        self.assertTrue(any(m.get("role") == "tool"
                            for m in second_messages))
        self.assertEqual(records[1]["messages"][-1]["content"],
                         "There are two apples.")
        # Transcript reconstruction also works for this session.
        transcript = training.export_transcript(session_dir)
        self.assertEqual(len(transcript), 2)
        self.assertEqual(transcript[0]["metadata"]["mode"], "transcript")
        self.assertEqual(transcript[1]["messages"][-1]["content"],
                         "There are two apples.")
        # The CLI flag exports the same JSONL.
        cli_out = os.path.join(self.workdir, "cli-train.jsonl")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        completed = subprocess.run(
            [sys.executable, "-m", "mini_code_cli", "--export-training",
             session_dir, "--export-out", cli_out],
            capture_output=True, text=True, timeout=30, cwd=root)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        with open(cli_out, "r", encoding="utf-8") as handle:
            self.assertEqual(len([l for l in handle if l.strip()]), 2)

    def test_export_exact_strips_earlier_reasoning_and_reports_missing_blobs(self):
        session_dir = tempfile.mkdtemp(dir=self.cache_dir)
        log = event_log.EventLog(session_dir)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "old",
             "reasoning_content": "earlier reasoning"},
            {"role": "user", "content": "new"},
        ]
        log.log_llm_request("main", messages, model="m", segment=0)
        req = [e for e in event_log.load_events(session_dir)
               if e["type"] == "llm_request"][-1]
        log.log_llm_response(req["request_id"], "main", content="reply",
                             reasoning_content="new reasoning", usage=USAGE,
                             ok=True, finish_reason="stop")
        records = training.export_exact(session_dir, include_reasoning=False)
        self.assertEqual(len(records), 1)
        self.assertNotIn("reasoning_content",
                         json.dumps(records[0]["messages"]))
        # Missing message blob: request skipped with a warning in the summary.
        bad_msgs = [{"role": "user", "content": "lost"}]
        log.log_llm_request("main", bad_msgs, model="m", segment=0)
        reqs = [e for e in event_log.load_events(session_dir)
                if e["type"] == "llm_request"]
        second = reqs[-1]
        log.log_llm_response(second["request_id"], "main", content="ok",
                             usage=USAGE, ok=True, finish_reason="stop")
        os.unlink(os.path.join(session_dir, event_log.BLOB_DIRNAME,
                               second["message_hashes"][0] + ".json"))
        out = os.path.join(self.workdir, "out.jsonl")
        summary = training.export_session(session_dir, out, mode="exact")
        self.assertEqual(summary["examples"], 1)
        self.assertEqual(summary["stats"]["skipped_missing_blobs"], 1)
        self.assertTrue(summary["warnings"])

    def test_transcript_include_failed_and_choose_mode_fallback(self):
        session_dir = tempfile.mkdtemp(dir=self.cache_dir)
        user = {"role": "user", "content": "hi"}
        empty_assistant = {"role": "assistant", "content": ""}
        persistence.save_history(
            [{"role": "system", "content": "sys"}, user, empty_assistant],
            self.cache_dir, os.path.basename(session_dir), 0)
        persistence.save_summary(
            [{"turn": 1, "what": "assistant (no response)", "history_file": 0,
              "index": 2}], self.cache_dir, os.path.basename(session_dir))
        self.assertEqual(training.export_transcript(session_dir), [])
        self.assertEqual(
            len(training.export_transcript(session_dir, include_failed=True)), 1)
        log = event_log.EventLog(session_dir)
        log.log_llm_request("plan_author", [user], model="m", segment=0)
        req = [e for e in event_log.load_events(session_dir)
               if e["type"] == "llm_request"][-1]
        log.log_llm_response(req["request_id"], "plan_author", content="plan",
                             usage=USAGE, ok=True, finish_reason="stop")
        # Auxiliary-only responses do not make auto mode choose exact.
        self.assertEqual(training.choose_mode(session_dir, "auto"),
                         "transcript")

    def test_mid_session_settings_change_is_logged(self):
        args = make_args(self.workdir, self.cache_dir, api_key="sk-secret-xyz")
        session = AgentSession(args, console=silent_console())
        with mock.patch.object(utils, "determine_vllm_model",
                               return_value=None):
            session.start_session()
        self.assertTrue(session._apply_settings({"plan": "on"},
                                                confirm_cache=False,
                                                announce=False))
        events = event_log.load_events(session.session_dir)
        self.assertEqual(events[0]["type"], "session_start")
        changes = [e for e in events if e["type"] == "settings_change"]
        self.assertEqual(len(changes), 1)
        change = changes[0]
        self.assertIn("plan", change["changes"])
        self.assertFalse(change["changes"]["plan"]["old"])
        self.assertTrue(change["changes"]["plan"]["new"])
        self.assertTrue(change["system_prompt_sha256"])
        self.assertNotEqual(change["system_prompt_sha256"],
                            events[0]["system_prompt_sha256"])
        self.assertNotIn("sk-secret-xyz", json.dumps(events))

    def test_compaction_event_and_clean_transcript_reconstruction(self):
        session_dir = tempfile.mkdtemp(dir=self.cache_dir)
        log = event_log.EventLog(session_dir)
        system = {"role": "system", "content": "sys"}
        user1 = {"role": "user", "content": "first question"}
        assistant1 = {"role": "assistant", "content": "first answer"}
        user2 = {"role": "user", "content": "current question"}
        summary = {"role": "user",
                   "content": "Here is a summary of our earlier conversation "
                              "so far:\nsummary text"}
        assistant2 = {"role": "assistant", "content": "second answer"}
        # Old segment and compacted segment on disk.
        persistence.save_history(
            [system, user1, assistant1, user2], self.cache_dir,
            os.path.basename(session_dir), 0)
        persistence.save_history(
            [system, summary, user2, assistant2], self.cache_dir,
            os.path.basename(session_dir), 1)
        for index, message in enumerate([system, user1, assistant1, user2]):
            log.emit("message", source=("system" if index == 0 else
                                        ("assistant" if index == 2 else "user")),
                     message_sha256=log.record_message(message),
                     segment=0, index=index, role=message["role"])
        compacted = [system, summary, user2]
        log.emit(
            "compaction", old_segment=0, new_segment=1, strategy="summarise",
            reason="test", old_message_count=4, new_message_count=3,
            summary_sha256=log.put_blob("summary text"),
            summary_chars=13, preserved_count=0, extra_count=0,
            plan_message_count=0, kept_tail_count=1,
            message_hashes=log.record_messages(compacted),
            message_sources=["system", "compaction_summary", "kept_tail"])
        log.emit("message", source="assistant",
                 message_sha256=log.record_message(assistant2),
                 segment=1, index=3, role="assistant")
        records = training.export_transcript(session_dir)
        # Two assistant turns, with no compaction summary or duplicated tail.
        self.assertEqual(len(records), 2)
        second = records[1]["messages"]
        contents = [(m["role"], m.get("content")) for m in second]
        self.assertEqual(contents, [
            ("system", "sys"),
            ("user", "first question"),
            ("assistant", "first answer"),
            ("user", "current question"),
            ("assistant", "second answer"),
        ])
        # Exact export marks compacted contexts and can exclude them.
        log.log_llm_request("main", [system, summary, user2],
                            model="m", segment=1, tools=[])
        request_id = "req-x"
        # Use the actual generated id from the last request event.
        last_request = [e for e in event_log.load_events(session_dir)
                        if e["type"] == "llm_request"][-1]
        # Re-request through the helper to get a known response pairing.
        rid = last_request["request_id"]
        log.log_llm_response(rid, "main", content="answer", usage=USAGE,
                             ok=True, finish_reason="stop")
        records = training.export_exact(session_dir)
        self.assertEqual(len(records), 1)
        meta = records[0]["metadata"]
        self.assertTrue(meta["context_compacted"])
        self.assertIn("compaction_summary", meta["synthetic_sources"])
        self.assertEqual(
            training.export_exact(session_dir, exclude_compacted=True), [])

    def test_compaction_rollover_logs_sources(self):
        args = make_args(self.workdir, self.cache_dir)
        session = AgentSession(args, console=silent_console())
        with mock.patch.object(utils, "determine_vllm_model",
                               return_value=None):
            session.start_session()
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "current"},
        ]
        with mock.patch.object(
                utils, "call_openai_server",
                return_value=("short summary", [], USAGE, None)):
            compacted, did_compact, new_index = maybe_compact(
                messages, args.url, "test-model", None, 30,
                {"prompt_tokens": 0, "completion_tokens": 0,
                 "total_tokens": 0, "llm_calls": 0, "tool_calls": 0},
                 history_index=0, token_limit=1, console=silent_console(),
                event_log=session.event_log)
        self.assertTrue(did_compact)
        self.assertEqual(new_index, 1)
        events = event_log.load_events(session.session_dir)
        compaction = [e for e in events if e["type"] == "compaction"][-1]
        self.assertEqual(compaction["old_segment"], 0)
        self.assertEqual(compaction["new_segment"], 1)
        self.assertEqual(compaction["strategy"], "summarise")
        self.assertEqual(len(compaction["message_hashes"]),
                         len(compaction["message_sources"]))
        self.assertIn("compaction_summary", compaction["message_sources"])
        self.assertIn("kept_tail", compaction["message_sources"])
        self.assertEqual(compaction["kept_tail_count"], 1)
        self.assertTrue(any(e["type"] == "llm_request"
                            and e["purpose"] == "compaction_summary"
                            for e in events))

    def test_continuous_memory_rollover_logs_aligned_checkpoint_provenance(self):
        args = make_args(self.workdir, self.cache_dir)
        session = AgentSession(args, console=silent_console())
        with mock.patch.object(utils, "determine_vllm_model",
                               return_value=None):
            session.start_session()
        session.event_log.emit("marker")
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "current"},
        ]
        stats = {"prompt_tokens": 0, "completion_tokens": 0,
                 "total_tokens": 0, "llm_calls": 0, "tool_calls": 0}
        with mock.patch.object(
                utils, "call_openai_server",
                side_effect=AssertionError("summariser must not be called")):
            compacted, did_compact, new_index = maybe_compact(
                messages, args.url, "test-model", None, 30, stats,
                history_index=0, token_limit=1, console=silent_console(),
                strategy="continuous_memory", event_log=session.event_log)
        self.assertTrue(did_compact)
        self.assertEqual(new_index, 1)
        self.assertIn("CONTINUOUS MEMORY CHECKPOINT", compacted[1]["content"])
        events = event_log.load_events(session.session_dir)
        compaction = [e for e in events if e["type"] == "compaction"][-1]
        self.assertEqual(compaction["strategy"], "continuous_memory")
        self.assertIsNone(compaction["summary_sha256"])
        self.assertEqual(compaction["message_sources"],
                         ["system", "compaction_checkpoint", "kept_tail"])
        self.assertEqual(len(compaction["message_hashes"]), len(compacted))
        for message, digest in zip(compacted, compaction["message_hashes"]):
            self.assertEqual(
                event_log.load_blob(session.session_dir, digest)["content"],
                message["content"])
        self.assertFalse(any(
            e["type"] == "llm_request"
            and e["purpose"] == "compaction_summary" for e in events))

    def test_prompt_cut_logs_cut_request_and_keeps_full_message_blob(self):
        args = make_args(self.workdir, self.cache_dir)
        args.prompt_cut_tokens = 1500
        args.prompt_cut_mode = "stable"
        args.prompt_cut_old_tool_chars = 200
        args.prompt_cut_keep_tool_messages = 1
        session = AgentSession(args, console=silent_console())
        session.start_new_session()
        full_output = "OLD-" + "x" * 6000
        session._append_message(
            {"role": "user", "content": "task"}, "user")
        session._append_message(
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "function": {"name": "run_shell_command",
                                         "arguments": "{}"}}]}, "assistant")
        session._append_message(
            {"role": "tool", "tool_call_id": "a", "content": full_output},
            "tool")
        session._append_message(
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "b", "function": {"name": "run_shell_command",
                                         "arguments": "{}"}}]}, "assistant")
        session._append_message(
            {"role": "tool", "tool_call_id": "b", "content": "recent"},
            "tool")
        stub = StubLLM([("done", [], USAGE, None)])
        with mock.patch.object(utils, "call_openai_server", new=stub):
            session._step()
        sent = next(m for m in stub.calls[0] if m.get("tool_call_id") == "a")
        self.assertLess(len(sent["content"]), 500)
        original = next(m for m in session.messages
                        if m.get("tool_call_id") == "a")
        self.assertEqual(original["content"], full_output)
        events = event_log.load_events(session.session_dir)
        request = [e for e in events if e["type"] == "llm_request"
                   and e["purpose"] == "main"][-1]
        logged = event_log.load_request_messages(session.session_dir, request)
        logged_tool = next(m for m in logged if m.get("tool_call_id") == "a")
        self.assertEqual(logged_tool["content"], sent["content"])
        message_event = [e for e in events if e["type"] == "message"
                         and e.get("source") == "tool"][0]
        stored = event_log.load_blob(session.session_dir,
                                     message_event["message_sha256"])
        self.assertEqual(stored["content"], full_output)

    def test_grounded_verifier_evidence_logged_and_active_key_redacted(self):
        secret = "sk-secret-evidence-value-123456"
        args = make_args(self.workdir, self.cache_dir, plan=True,
                         api_key=secret)
        args.grounded_verify = True
        args.verify_command = [f"printf 'evidence-marker {secret}'"]
        session = AgentSession(args, console=silent_console())
        session.start_new_session()
        session._append_message(
            {"role": "user", "content": "finish the task"}, "user")
        stub = StubLLM([("STATUS: INCOMPLETE", [], USAGE, None)])
        with mock.patch.object(utils, "call_openai_server", new=stub):
            status, _summary = session._verify_plan_completion()
        self.assertIsNotNone(status)
        events = event_log.load_events(session.session_dir)
        request = [e for e in events if e["type"] == "llm_request"
                   and e["purpose"] == "plan_verify"][-1]
        messages = event_log.load_request_messages(session.session_dir,
                                                  request)
        prompt_text = messages[0]["content"]
        self.assertIn("evidence-marker", prompt_text)
        self.assertNotIn(secret, prompt_text)
        with open(os.path.join(session.session_dir, "events.jsonl"),
                  encoding="utf-8") as handle:
            raw = handle.read()
        self.assertNotIn(secret, raw)

    def test_export_exact_classifies_clipped_synthetic_messages(self):
        log = event_log.EventLog(self.cache_dir)
        original = {
            "role": "user",
            "content": ("Plan verification (from CURRENT_PLAN.md):\n"
                        + "x" * 5000),
        }
        log.record_message(original)
        clipped = dict(original)
        clipped["content"] = prompt_cut.clip_text(original["content"], 200)
        request_id = log.log_llm_request(
            "main",
            [{"role": "system", "content": "sys"}, clipped],
            model="m", segment=0)
        log.log_llm_response(request_id, "main", content="ok", usage=USAGE,
                             finish_reason="stop")
        records = training.export_exact(self.cache_dir)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["messages"][1]["content"], clipped["content"])
        self.assertIn("plan_verify",
                      record["metadata"]["synthetic_sources"])
        self.assertFalse(record["metadata"]["context_compacted"])


if __name__ == "__main__":
    unittest.main()
