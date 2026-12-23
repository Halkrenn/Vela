from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import providers
import vela


REQUIRED_JSON_KEYS = {
    "ok",
    "model",
    "provider",
    "cwd",
    "reply",
    "elapsed_ms",
    "tokens",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "usd",
    "tool_rounds",
    "tool_calls",
    "finish_reason",
    "warning",
    "error",
    "transcript",
}


class TestHeadless(unittest.TestCase):
    def _make_session(
        self,
        tmp: Path,
        model: str = "openrouter:test/model",
        env_text: str = "OPENROUTER_API_KEY=sk-test\n",
    ) -> vela.VelaSession:
        env_path = tmp / ".env"
        if env_text:
            env_path.write_text(env_text, encoding="utf-8")
        state_path = tmp / ".vela_state.json"
        data_dir = tmp / "data"
        cwd = tmp / "work"
        cwd.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(providers, "get_all_provider_statuses", return_value=[]):
            return vela.VelaSession(
                env_path=env_path,
                state_path=state_path,
                initial_model=model,
                cwd=cwd,
                stream_tty=False,
                data_dir=data_dir,
            )

    def test_headless_text_mode_clean_stdout_and_stderr_traces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess = self._make_session(Path(td))
            stdout = io.StringIO()
            stderr = io.StringIO()

            def fake_stream(model_spec, messages, env_path, system_prompt="", on_event=None, **kwargs):
                if on_event:
                    on_event({"type": "status", "text": "thinking"})
                    on_event({"type": "tool_start", "command": "echo hi"})
                    on_event({"type": "delta", "text": "Hello "})
                    on_event({"type": "delta", "text": "world!"})
                    on_event({"type": "usage", "total_tokens": 42, "input_tokens": 30, "output_tokens": 12})
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": model_spec,
                    "reply": "Hello world!",
                    "elapsed_ms": 120,
                    "tokens": 42,
                    "input_tokens": 30,
                    "output_tokens": 12,
                    "cached_tokens": 0,
                    "cache_write_tokens": None,
                    "tool_rounds": 1,
                    "tool_calls": 1,
                    "usd": 0.001,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream):
                rc = vela.run_headless(
                    sess,
                    "say hello",
                    output_format="text",
                    stdout=stdout,
                    stderr=stderr,
                )

            self.assertEqual(rc, 0)
            self.assertEqual(stdout.getvalue(), "Hello world!\n")
            self.assertNotIn("$ echo hi", stdout.getvalue())
            self.assertNotIn("\x1b[", stdout.getvalue())
            self.assertIn("$ echo hi", stderr.getvalue())
            self.assertFalse(sess.transcript_path.exists())

    def test_headless_json_mode_schema_and_transcript_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sess = self._make_session(base)
            transcript_out = base / "out" / "transcript.json"
            stdout = io.StringIO()
            stderr = io.StringIO()

            def fake_stream(model_spec, messages, env_path, system_prompt="", on_event=None, **kwargs):
                if on_event:
                    on_event({"type": "tool_start", "command": "ls"})
                    on_event({"type": "delta", "text": "All good."})
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": "openrouter:test/model",
                    "reply": "All good.",
                    "elapsed_ms": 250,
                    "tokens": 1000,
                    "input_tokens": 800,
                    "output_tokens": 200,
                    "cached_tokens": 400,
                    "cache_write_tokens": 50,
                    "tool_rounds": 1,
                    "tool_calls": 2,
                    "usd": 0.0042,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream):
                rc = vela.run_headless(
                    sess,
                    "inspect files",
                    output_format="json",
                    transcript_out=transcript_out,
                    stdout=stdout,
                    stderr=stderr,
                )

            self.assertEqual(rc, 0)
            raw_out = stdout.getvalue()
            lines = [ln for ln in raw_out.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1, f"Expected single JSON object line, got: {raw_out!r}")
            data = json.loads(lines[0])
            self.assertEqual(set(data.keys()), REQUIRED_JSON_KEYS)
            self.assertTrue(data["ok"])
            self.assertEqual(data["model"], "openrouter:test/model")
            self.assertEqual(data["provider"], "openrouter")
            self.assertEqual(data["cwd"], str(sess.cwd))
            self.assertEqual(data["reply"], "All good.")
            self.assertEqual(data["elapsed_ms"], 250)
            self.assertEqual(data["tokens"], 1000)
            self.assertEqual(data["input_tokens"], 800)
            self.assertEqual(data["output_tokens"], 200)
            self.assertEqual(data["cached_tokens"], 400)
            self.assertEqual(data["cache_write_tokens"], 50)
            self.assertAlmostEqual(data["usd"], 0.0042)
            self.assertEqual(data["tool_rounds"], 1)
            self.assertEqual(data["tool_calls"], 2)
            self.assertEqual(data["finish_reason"], "stop")
            self.assertEqual(data["warning"], "")
            self.assertIsNone(data["error"])
            self.assertIsInstance(data["transcript"], list)
            self.assertEqual(len(data["transcript"]), 2)
            self.assertTrue(data["transcript"][0]["content"].startswith("[session: "))
            self.assertEqual(data["transcript"][1], {"role": "assistant", "content": "All good."})

            self.assertTrue(transcript_out.exists())
            saved = json.loads(transcript_out.read_text(encoding="utf-8"))
            self.assertEqual(saved, data["transcript"])
            self.assertFalse(sess.transcript_path.exists())

    def test_headless_stream_json_emits_ndjson_and_final_result(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess = self._make_session(Path(td))
            stdout = io.StringIO()
            stderr = io.StringIO()

            def fake_stream(model_spec, messages, env_path, system_prompt="", on_event=None, **kwargs):
                if on_event:
                    on_event({"type": "status", "text": "thinking"})
                    on_event({"type": "tool_start", "command": "pwd"})
                    on_event({"type": "tool_output", "command": "pwd", "output": "/tmp"})
                    on_event({"type": "tool_end", "command": "pwd", "exit_code": 0, "timed_out": False})
                    on_event({"type": "delta", "text": "Done"})
                    on_event({"type": "usage", "total_tokens": 120, "input_tokens": 100, "output_tokens": 20})
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": "openrouter:test/model",
                    "reply": "Done",
                    "elapsed_ms": 95,
                    "tokens": 120,
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cached_tokens": None,
                    "cache_write_tokens": None,
                    "tool_rounds": 1,
                    "tool_calls": 1,
                    "usd": 0.001,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream):
                rc = vela.run_headless(
                    sess,
                    "where am i",
                    output_format="stream-json",
                    stdout=stdout,
                    stderr=stderr,
                )

            self.assertEqual(rc, 0)
            raw_lines = [ln for ln in stdout.getvalue().splitlines() if ln.strip()]
            self.assertGreaterEqual(len(raw_lines), 4)
            events = [json.loads(ln) for ln in raw_lines]
            types = [e.get("type") for e in events]
            self.assertIn("tool_start", types)
            self.assertIn("tool_output", types)
            self.assertIn("tool_end", types)
            self.assertIn("delta", types)
            self.assertIn("usage", types)
            self.assertEqual(events[-1]["type"], "result")
            self.assertTrue(events[-1]["ok"])
            self.assertEqual(set(events[-1].keys()), REQUIRED_JSON_KEYS | {"type"})

    def test_headless_timeout_clamps_active_bash_and_preserves_partial_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sess = self._make_session(base, model="openrouter:test/model")
            transcript_out = base / "timeout_transcript.json"
            stdout = io.StringIO()
            stderr = io.StringIO()

            # Pre-warm bash probe cache so one-time Windows probe doesn't consume turn deadline.
            providers.find_bash_bin()
            py_exe = sys.executable.replace("\\", "/")
            prefix = "& " if providers._is_windows() and providers.find_bash_bin() is None else ""
            fast_cmd = "echo fast"
            slow_cmd = f'{prefix}"{py_exe}" -c "import time; time.sleep(10)"'

            round_counter = {"n": 0}
            orig_run_bash = providers._run_bash_tool
            bash_calls = {"n": 0}

            def dispatch_bash(command, cwd, timeout_seconds=120, on_event=None, transcript_path=None, deadline=None):
                bash_calls["n"] += 1
                if bash_calls["n"] == 1:
                    if on_event:
                        on_event({"type": "tool_start", "command": command.strip()})
                    return "fast\n[exit_code: 0]"
                return orig_run_bash(
                    command,
                    cwd,
                    timeout_seconds=timeout_seconds,
                    on_event=on_event,
                    transcript_path=transcript_path,
                    deadline=deadline,
                )

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0, deadline: float | None = None):
                r = round_counter["n"]
                round_counter["n"] += 1
                if r == 0:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_fast",
                                    "function": {"name": "bash", "arguments": json.dumps({"command": fast_cmd})},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                    yield {
                        "usage": {
                            "prompt_tokens": 400,
                            "completion_tokens": 100,
                            "total_tokens": 500,
                            "prompt_tokens_details": {"cached_tokens": 200},
                            "cost": 0.01,
                        }
                    }
                else:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_slow",
                                    "function": {"name": "bash", "arguments": json.dumps({"command": slow_cmd})},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                    yield {
                        "usage": {
                            "prompt_tokens": 450,
                            "completion_tokens": 50,
                            "total_tokens": 500,
                            "prompt_tokens_details": {"cached_tokens": 250},
                            "cost": 0.01,
                        }
                    }

            t0 = time.monotonic()
            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse),
                mock.patch.object(providers, "_run_bash_tool", side_effect=dispatch_bash),
            ):
                rc = vela.run_headless(
                    sess,
                    "run fast then slow",
                    output_format="json",
                    timeout_s=0.6,
                    transcript_out=transcript_out,
                    stdout=stdout,
                    stderr=stderr,
                )
            elapsed = time.monotonic() - t0

            self.assertEqual(round_counter["n"], 2, "Expected round 2 to execute and be clamped by deadline")
            self.assertEqual(bash_calls["n"], 2)
            self.assertLess(elapsed, 3.5, f"Turn timeout took too long: {elapsed:.2f}s")
            self.assertEqual(rc, 1)
            data = json.loads(stdout.getvalue().strip())
            self.assertEqual(set(data.keys()), REQUIRED_JSON_KEYS)
            self.assertFalse(data["ok"])
            self.assertIsNotNone(data["error"])
            self.assertIn("timed out", data["error"].lower())
            self.assertIsNotNone(data["tokens"])
            self.assertGreaterEqual(data["tokens"], 500)
            self.assertIsNotNone(data["cached_tokens"])
            self.assertGreaterEqual(data["cached_tokens"], 200)
            self.assertIsNotNone(data["usd"])
            self.assertGreaterEqual(data["usd"], 0.01)
            self.assertGreaterEqual(data["tool_rounds"], 1)
            self.assertGreaterEqual(data["tool_calls"], 1)
            self.assertIsInstance(data["transcript"], list)
            self.assertGreaterEqual(len(data["transcript"]), 1)
            self.assertTrue(transcript_out.exists())
            self.assertEqual(json.loads(transcript_out.read_text(encoding="utf-8")), data["transcript"])
            self.assertFalse(sess.transcript_path.exists())

    def test_headless_max_rounds_exits_zero_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sess = self._make_session(base, model="openrouter:test/model")
            stdout = io.StringIO()
            stderr = io.StringIO()

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0, deadline: float | None = None):
                yield {
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_loop",
                                "function": {"name": "bash", "arguments": '{"command": "echo hi"}'},
                            }]
                        },
                        "finish_reason": "tool_calls",
                    }]
                }
                yield {"usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}

            def fake_bash(name, raw_args, preset, cwd, on_event, transcript_path=None, deadline=None):
                return ({"command": "echo hi"}, "hi\n[exit_code: 0]", False)

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                rc = vela.run_headless(
                    sess,
                    "loop",
                    output_format="json",
                    max_rounds=1,
                    stdout=stdout,
                    stderr=stderr,
                )

            self.assertEqual(rc, 0)
            data = json.loads(stdout.getvalue().strip())
            self.assertTrue(data["ok"])
            self.assertEqual(data["finish_reason"], "max_rounds")
            self.assertTrue(data["warning"])
            self.assertIn("1", data["warning"])
            self.assertEqual(data["tool_rounds"], 1)

    def test_headless_keyboard_interrupt_exits_130_with_partial_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sess = self._make_session(base, model="openrouter:test/model")
            transcript_out = base / "interrupt_transcript.json"
            stdout = io.StringIO()
            stderr = io.StringIO()

            round_counter = {"n": 0}

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0, deadline: float | None = None):
                r = round_counter["n"]
                round_counter["n"] += 1
                if r == 0:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "bash", "arguments": '{"command": "echo ok"}'},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                    yield {
                        "usage": {
                            "prompt_tokens": 250,
                            "completion_tokens": 50,
                            "total_tokens": 300,
                            "prompt_tokens_details": {"cached_tokens": 100},
                            "cost": 0.005,
                        }
                    }
                else:
                    raise KeyboardInterrupt()

            def fake_bash(name, raw_args, preset, cwd, on_event, transcript_path=None, deadline=None):
                return ({"command": "echo ok"}, "ok\n[exit_code: 0]", False)

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                rc = vela.run_headless(
                    sess,
                    "interrupt me",
                    output_format="json",
                    transcript_out=transcript_out,
                    stdout=stdout,
                    stderr=stderr,
                )

            self.assertEqual(rc, 130)
            data = json.loads(stdout.getvalue().strip())
            self.assertEqual(set(data.keys()), REQUIRED_JSON_KEYS)
            self.assertFalse(data["ok"])
            self.assertEqual(data["error"], "interrupted")
            self.assertEqual(data["tokens"], 300)
            self.assertEqual(data["cached_tokens"], 100)
            self.assertAlmostEqual(data["usd"], 0.005)
            self.assertEqual(data["tool_rounds"], 1)
            self.assertEqual(data["tool_calls"], 1)
            self.assertTrue(transcript_out.exists())
            self.assertEqual(json.loads(transcript_out.read_text(encoding="utf-8")), data["transcript"])
            self.assertFalse(sess.transcript_path.exists())

    def test_cli_stdin_piping_triggers_headless_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            env_path = base / ".env"
            env_path.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")

            fake_stdin = io.StringIO("hello from pipe")
            fake_stdout = io.StringIO()
            fake_stderr = io.StringIO()
            captured_prompts: list[str] = []

            def fake_stream(model_spec, messages, env_p, system_prompt="", on_event=None, **kwargs):
                captured_prompts.append(messages[-1]["content"])
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": model_spec,
                    "reply": "piped reply",
                    "elapsed_ms": 50,
                    "tokens": 25,
                    "input_tokens": 20,
                    "output_tokens": 5,
                    "cached_tokens": 0,
                    "cache_write_tokens": None,
                    "tool_rounds": 0,
                    "tool_calls": 0,
                    "usd": 0.0001,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            argv = [
                "vela",
                "--env",
                str(env_path),
                "--cwd",
                str(base),
                "--model",
                "openrouter:test/m",
                "--output-format",
                "json",
            ]

            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(sys, "stdin", fake_stdin),
                mock.patch.object(sys, "stdout", fake_stdout),
                mock.patch.object(sys, "stderr", fake_stderr),
                mock.patch.object(providers, "get_all_provider_statuses", return_value=[]),
                mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream),
                mock.patch.object(vela.VelaSession, "run", side_effect=AssertionError("Interactive run() must not be called")),
            ):
                try:
                    vela.main()
                except SystemExit as exc:
                    self.assertEqual(exc.code, 0)

            self.assertEqual(len(captured_prompts), 1)
            self.assertIn("hello from pipe", captured_prompts[0])
            data = json.loads(fake_stdout.getvalue().strip())
            self.assertEqual(set(data.keys()), REQUIRED_JSON_KEYS)
            self.assertTrue(data["ok"])
            self.assertEqual(data["reply"], "piped reply")
            self.assertEqual(data["model"], "openrouter:test/m")

    def test_per_command_timeout_still_returns_output_when_turn_deadline_not_exceeded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            py_exe = sys.executable.replace("\\", "/")
            prefix = "& " if providers._is_windows() and providers.find_bash_bin() is None else ""
            slow_cmd = f'{prefix}"{py_exe}" -c "import time; time.sleep(5)"'
            far_deadline = time.monotonic() + 30.0
            out = providers._run_bash_tool(slow_cmd, Path(td), timeout_seconds=1, deadline=far_deadline)
            self.assertIn("[timed out after 1s]", out)
            self.assertIn("[exit_code: -1]", out)

    def test_oauth_providers_treat_zero_timeout_as_unlimited(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # CodexAppServerSession.run_turn with timeout_s=0.0 does not immediately time out
            sess = providers.CodexAppServerSession(cwd=Path(td), timeout_s=0.0)
            sess._notifs.put({"method": "item/agentMessage/delta", "params": {"delta": "codex ok"}})
            sess._notifs.put({"method": "turn/completed", "params": {"turn": {"status": "completed"}}})
            with (
                mock.patch.object(sess, "_ensure_thread", return_value="thr_1"),
                mock.patch.object(sess, "_request", return_value={"turn": {"id": "turn_1"}}),
            ):
                res = sess.run_turn("gpt-5-codex", "hi", timeout_s=0.0)
            self.assertEqual(res["reply"], "codex ok")

            # _stream_google_oauth with timeout_s=0.0 does not immediately time out
            fake_proc = mock.MagicMock()
            lines = iter([
                '{"event": "result", "result": {"response": "agy ok"}}\n',
                "",
            ])
            fake_proc.stdout.readline.side_effect = lambda: next(lines)
            fake_proc.stderr.readline.return_value = ""
            fake_proc.wait.return_value = 0
            with (
                mock.patch.object(providers, "find_agy_bin", return_value="agy"),
                mock.patch.object(providers.subprocess, "Popen", return_value=fake_proc),
            ):
                res_agy = providers._stream_google_oauth("gemini-test", "hi", cwd=Path(td), timeout_s=0.0)
            self.assertEqual(res_agy["reply"], "agy ok")

    def test_headless_missing_model_and_cli_image_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sess = self._make_session(base, model="", env_text="")
            stdout = io.StringIO()
            stderr = io.StringIO()
            rc = vela.run_headless(sess, "hello", output_format="json", stdout=stdout, stderr=stderr)
            self.assertEqual(rc, 1)
            data = json.loads(stdout.getvalue().strip())
            self.assertEqual(set(data.keys()), REQUIRED_JSON_KEYS)
            self.assertFalse(data["ok"])
            self.assertTrue(data["error"])

            # Missing --image file triggers parser error (SystemExit code 2)
            missing_img = str(base / "does_not_exist.png")
            with (
                mock.patch.object(sys, "argv", ["vela", "-p", "hi", "--image", missing_img]),
                mock.patch.object(sys, "stderr", io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as cm:
                    vela.main()
                self.assertEqual(cm.exception.code, 2)

    def test_interactive_turn_handles_turn_execution_error_and_dash_stdin_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            out_lines: list[str] = []
            env_path = base / ".env"
            env_path.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")
            with mock.patch.object(providers, "get_all_provider_statuses", return_value=[]):
                sess = vela.VelaSession(
                    env_path=env_path,
                    state_path=base / ".vela_state.json",
                    initial_model="openrouter:test/model",
                    cwd=base,
                    out_fn=out_lines.append,
                    delta_fn=lambda _s: None,
                    stream_tty=False,
                    data_dir=base / "data",
                )
            try:
                with mock.patch.object(
                    providers,
                    "stream_model_messages",
                    side_effect=providers.TurnExecutionError("interrupted", partial_result={}, interrupted=True),
                ):
                    sess._turn("hi")
                self.assertIn("[interrupted]\n", out_lines)

                out_lines.clear()
                with mock.patch.object(
                    providers,
                    "stream_model_messages",
                    side_effect=providers.TurnExecutionError("Turn timed out.", partial_result={}, interrupted=False),
                ):
                    sess._turn("hi")
                self.assertIn("[error] Turn timed out.\n", out_lines)
            finally:
                sess.close()

            # Verify -p - reads prompt from stdin and passes valid --image path through
            img_file = base / "sample.png"
            img_file.write_bytes(b"\x89PNG\r\n\x1a\n")
            captured: dict[str, Any] = {}

            def fake_run_headless(session, prompt, **kwargs):
                captured["prompt"] = prompt
                captured["images"] = kwargs.get("images")
                session.close()
                return 0

            with (
                mock.patch.object(sys, "argv", ["vela", "--env", str(env_path), "--model", "openrouter:test/m", "-p", "-", "--image", str(img_file)]),
                mock.patch.object(sys, "stdin", io.StringIO("from dash stdin")),
                mock.patch.object(vela, "run_headless", side_effect=fake_run_headless),
            ):
                vela.main()

            self.assertEqual(captured["prompt"], "from dash stdin")
            self.assertEqual(captured["images"], [str(img_file)])

            # Verify _iter_sse_json raises TimeoutError immediately on expired deadline
            with self.assertRaises(TimeoutError):
                list(
                    providers._iter_sse_json(
                        "https://example.invalid/sse",
                        headers={},
                        payload={},
                        deadline=time.monotonic() - 1.0,
                    )
                )

    def test_google_oauth_timeout_uses_drain_false_and_posix_start_new_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            unblock = threading.Event()
            fake_proc = mock.MagicMock()
            fake_proc.pid = 424242
            fake_proc.poll.return_value = None

            def _blocking_readline() -> str:
                unblock.wait(timeout=2.0)
                return ""

            def _on_kill() -> None:
                fake_proc.poll.return_value = -9
                unblock.set()

            fake_proc.stdout.readline.side_effect = _blocking_readline
            fake_proc.stderr.readline.side_effect = _blocking_readline
            fake_proc.kill.side_effect = _on_kill
            fake_proc.wait.return_value = -9
            fake_proc.communicate.side_effect = AssertionError(
                "communicate() must not be called while _pump/_pump_err own stdout/stderr"
            )

            with (
                mock.patch.object(providers, "find_agy_bin", return_value="agy"),
                mock.patch.object(providers, "_is_windows", return_value=False),
                mock.patch.object(providers.os, "killpg", side_effect=lambda _pid, _sig: _on_kill(), create=True),
                mock.patch.object(providers.subprocess, "Popen", return_value=fake_proc) as popen_mock,
            ):
                with self.assertRaises(providers.TurnExecutionError) as cm:
                    providers._stream_google_oauth(
                        "gemini-test",
                        "hi",
                        cwd=Path(td),
                        timeout_s=0.15,
                    )

            self.assertIn("timed out", str(cm.exception).lower())
            self.assertFalse(cm.exception.interrupted)
            self.assertTrue(popen_mock.call_args.kwargs.get("start_new_session"))
            fake_proc.communicate.assert_not_called()
            fake_proc.wait.assert_called()

    def test_iter_sse_json_tightens_deadline_immediately_after_urlopen(self) -> None:
        # Case A: slow headers consume part of the budget -> settimeout tightened before first line read
        recorded_timeouts: list[float] = []
        timeouts_before_first_iter: list[float] = []

        class FakeSock:
            def settimeout(self, t: float) -> None:
                recorded_timeouts.append(t)

        class FakeResp:
            def __init__(self, lines: list[bytes]) -> None:
                self._lines = lines
                self.fp = mock.MagicMock()
                self.fp.raw._sock = FakeSock()

            def __enter__(self) -> FakeResp:
                return self

            def __exit__(self, *args: Any) -> bool:
                return False

            def __iter__(self):
                timeouts_before_first_iter.extend(recorded_timeouts)
                return iter(self._lines)

        def fake_urlopen_slow(req: Any, timeout: float | None = None) -> FakeResp:
            time.sleep(0.06)
            return FakeResp([b'data: {"ok": true}\n', b"data: [DONE]\n"])

        deadline = time.monotonic() + 0.5
        with mock.patch.object(providers.urllib.request, "urlopen", side_effect=fake_urlopen_slow):
            items = list(
                providers._iter_sse_json(
                    "https://example.invalid/sse",
                    headers={},
                    payload={},
                    deadline=deadline,
                )
            )
        self.assertEqual(items, [{"ok": True}])
        self.assertEqual(
            len(timeouts_before_first_iter),
            1,
            f"Expected settimeout immediately after urlopen before iteration, got: {timeouts_before_first_iter}",
        )
        self.assertGreater(timeouts_before_first_iter[0], 0.0)
        self.assertLess(timeouts_before_first_iter[0], 0.48)

        # Case B: headers finish after deadline -> raises TimeoutError before reading body
        iter_entered = False

        class ExpiredResp(FakeResp):
            def __iter__(self):
                nonlocal iter_entered
                iter_entered = True
                return iter(self._lines)

        def fake_urlopen_expired(req: Any, timeout: float | None = None) -> ExpiredResp:
            time.sleep(0.06)
            return ExpiredResp([b'data: {"late": true}\n'])

        with mock.patch.object(providers.urllib.request, "urlopen", side_effect=fake_urlopen_expired):
            with self.assertRaises(TimeoutError):
                list(
                    providers._iter_sse_json(
                        "https://example.invalid/sse",
                        headers={},
                        payload={},
                        deadline=time.monotonic() + 0.02,
                    )
                )
        self.assertFalse(iter_entered, "Should raise TimeoutError before iterating response body")

    def test_headless_transcript_out_expands_tilde(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess = self._make_session(Path(td))
            stdout = io.StringIO()
            stderr = io.StringIO()
            written_paths: list[Path] = []

            def fake_stream(model_spec, messages, env_path, system_prompt="", on_event=None, **kwargs):
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": model_spec,
                    "reply": "ok",
                    "elapsed_ms": 10,
                    "tokens": 5,
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "cached_tokens": 0,
                    "cache_write_tokens": None,
                    "tool_rounds": 0,
                    "tool_calls": 0,
                    "usd": 0.0,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            def fake_atomic_write(path: Path, text: str, **kwargs: Any) -> None:
                written_paths.append(path)

            with (
                mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream),
                mock.patch.object(providers, "_atomic_write_text", side_effect=fake_atomic_write),
            ):
                rc = vela.run_headless(
                    sess,
                    "hi",
                    output_format="json",
                    transcript_out="~/vela_tilde_test/transcript.json",
                    stdout=stdout,
                    stderr=stderr,
                )

            self.assertEqual(rc, 0)
            self.assertIn(Path("~/vela_tilde_test/transcript.json").expanduser(), written_paths)
            self.assertNotIn(Path("~/vela_tilde_test/transcript.json"), written_paths)


if __name__ == "__main__":
    unittest.main()
