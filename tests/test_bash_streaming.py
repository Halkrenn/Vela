from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import providers
import vela


def _python_cmd(code: str) -> str:
    py_exe = sys.executable.replace("\\", "/")
    prefix = "& " if providers._is_windows() and providers.find_bash_bin() is None else ""
    return f'{prefix}"{py_exe}" -u -c "{code}"'


class TestBashStreaming(unittest.TestCase):
    def setUp(self) -> None:
        providers.find_bash_bin()

    def _make_session(self, tmp: Path, out_lines: list[str] | None = None, delta_chunks: list[str] | None = None) -> vela.VelaSession:
        env_path = tmp / ".env"
        env_path.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")
        state_path = tmp / ".vela_state.json"
        data_dir = tmp / "data"
        cwd = tmp / "work"
        cwd.mkdir(parents=True, exist_ok=True)
        out_fn = (out_lines.append if out_lines is not None else print)
        delta_fn = (delta_chunks.append if delta_chunks is not None else None)
        with mock.patch.object(providers, "get_all_provider_statuses", return_value=[]):
            return vela.VelaSession(
                env_path=env_path,
                state_path=state_path,
                initial_model="openrouter:test/model",
                cwd=cwd,
                out_fn=out_fn,
                delta_fn=delta_fn,
                stream_tty=False,
                data_dir=data_dir,
            )

    def test_bash_streams_chunks_incrementally_before_exit(self) -> None:
        events: list[tuple[float, dict[str, Any]]] = []

        def on_event(evt: dict[str, Any]) -> None:
            events.append((time.monotonic(), dict(evt)))

        cmd = _python_cmd("import time; print('line1', flush=True); time.sleep(0.35); print('line2', flush=True)")
        with tempfile.TemporaryDirectory() as td:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                output = providers._run_bash_tool(cmd, Path(td), timeout_seconds=10, on_event=on_event)

        res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(res_warnings, [], f"Unexpected ResourceWarning(s): {res_warnings}")

        tool_output_events = [(t, e) for t, e in events if e.get("type") == "tool_output"]
        tool_end_events = [(t, e) for t, e in events if e.get("type") == "tool_end"]

        self.assertGreaterEqual(len(tool_output_events), 2, f"Expected incremental tool_output events, got: {events}")
        self.assertEqual(len(tool_end_events), 1, f"Expected exactly one tool_end event, got: {events}")

        end_t, end_evt = tool_end_events[0]
        line1_events = [(t, e) for t, e in tool_output_events if "line1" in str(e.get("chunk", ""))]
        self.assertTrue(line1_events, f"Expected tool_output event with chunk containing 'line1', got: {tool_output_events}")

        line1_t = line1_events[0][0]
        self.assertGreaterEqual(
            end_t - line1_t,
            0.15,
            f"Expected line1 chunk at least 0.15s before tool_end, got delta={end_t - line1_t:.3f}s",
        )

        # All tool_output events must arrive before tool_end (index order)
        end_idx = next(i for i, (_, e) in enumerate(events) if e.get("type") == "tool_end")
        output_idxs = [i for i, (_, e) in enumerate(events) if e.get("type") == "tool_output"]
        self.assertTrue(all(i < end_idx for i in output_idxs), f"tool_output arrived after tool_end: {events}")

        self.assertEqual(end_evt.get("exit_code"), 0)
        self.assertIs(end_evt.get("timed_out"), False)
        self.assertIsInstance(end_evt.get("elapsed_ms"), int)

        self.assertIn("line1", output)
        self.assertIn("line2", output)
        self.assertIn("[exit_code: 0]", output)

    def test_bash_streaming_enforces_timeout_and_head_tail_cap(self) -> None:
        sleep_cmd = _python_cmd("import time; time.sleep(10)")

        # (a) Per-command timeout
        with tempfile.TemporaryDirectory() as td:
            events_a: list[dict[str, Any]] = []
            t0 = time.monotonic()
            with warnings.catch_warnings(record=True) as caught_a:
                warnings.simplefilter("always", ResourceWarning)
                out_a = providers._run_bash_tool(
                    sleep_cmd,
                    Path(td),
                    timeout_seconds=1,
                    on_event=events_a.append,
                )
            elapsed_a = time.monotonic() - t0

        self.assertLess(elapsed_a, 4.0, f"Per-command timeout took too long: {elapsed_a:.2f}s")
        self.assertEqual([w for w in caught_a if issubclass(w.category, ResourceWarning)], [])
        end_a = [e for e in events_a if e.get("type") == "tool_end"]
        self.assertEqual(len(end_a), 1)
        self.assertIs(end_a[0].get("timed_out"), True)
        self.assertEqual(end_a[0].get("exit_code"), -1)
        self.assertIsInstance(end_a[0].get("elapsed_ms"), int)
        self.assertIn("[timed out after 1s]", out_a)
        self.assertIn("[exit_code: -1]", out_a)

        # (b) Turn deadline timeout
        with tempfile.TemporaryDirectory() as td:
            events_b: list[dict[str, Any]] = []
            t0 = time.monotonic()
            with warnings.catch_warnings(record=True) as caught_b:
                warnings.simplefilter("always", ResourceWarning)
                with self.assertRaises(TimeoutError) as ctx:
                    providers._run_bash_tool(
                        sleep_cmd,
                        Path(td),
                        timeout_seconds=120,
                        deadline=time.monotonic() + 0.5,
                        on_event=events_b.append,
                    )
            elapsed_b = time.monotonic() - t0

        self.assertEqual(str(ctx.exception), "Turn timed out.")
        self.assertLess(elapsed_b, 4.0, f"Turn deadline timeout took too long: {elapsed_b:.2f}s")
        self.assertEqual([w for w in caught_b if issubclass(w.category, ResourceWarning)], [])
        end_b = [e for e in events_b if e.get("type") == "tool_end"]
        self.assertEqual(len(end_b), 1)
        self.assertIs(end_b[0].get("timed_out"), True)
        self.assertEqual(end_b[0].get("exit_code"), -1)
        self.assertIsInstance(end_b[0].get("elapsed_ms"), int)

        # (c) Output > BASH_MAX_OUTPUT_CHARS head+tail truncation
        big_cmd = _python_cmd("import sys; sys.stdout.write('A'*25000 + 'B'*25000); sys.stdout.flush()")
        with tempfile.TemporaryDirectory() as td:
            events_c: list[dict[str, Any]] = []
            out_c = providers._run_bash_tool(
                big_cmd,
                Path(td),
                timeout_seconds=15,
                on_event=events_c.append,
            )

        self.assertIn("... [truncated ", out_c)
        self.assertIn(" chars] ...", out_c)
        self.assertTrue(out_c.startswith("A" * 1000))
        self.assertIn("B" * 1000, out_c)
        self.assertIn("[exit_code: 0]", out_c)
        end_c = [e for e in events_c if e.get("type") == "tool_end"]
        self.assertEqual(len(end_c), 1)
        self.assertEqual(end_c[0].get("exit_code"), 0)

    def test_interactive_and_stream_json_handle_tool_output_events(self) -> None:
        # Interactive VelaSession._turn
        with tempfile.TemporaryDirectory() as td:
            out_lines: list[str] = []
            delta_chunks: list[str] = []
            sess = self._make_session(Path(td), out_lines=out_lines, delta_chunks=delta_chunks)

            def fake_stream_interactive(model_spec, messages, env_path, system_prompt="", on_event=None, **kwargs):
                if on_event:
                    on_event({"type": "tool_start", "command": "seq 1 100"})
                    for i in range(100):
                        on_event({"type": "tool_output", "chunk": f"row-{i}\n"})
                    on_event({"type": "tool_end", "exit_code": 0, "timed_out": False, "elapsed_ms": 42})
                    on_event({"type": "delta", "text": "Finished."})
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": model_spec,
                    "reply": "Finished.",
                    "elapsed_ms": 80,
                    "tokens": 50,
                    "input_tokens": 40,
                    "output_tokens": 10,
                    "cached_tokens": 0,
                    "cache_write_tokens": None,
                    "tool_rounds": 1,
                    "tool_calls": 1,
                    "usd": 0.001,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream_interactive):
                reply = sess._turn("run seq")

            self.assertEqual(reply, "Finished.")
            preview_lines = [ln for ln in out_lines if ln.startswith("    | ")]
            self.assertTrue(any("row-0" in ln for ln in preview_lines), f"Expected row-0 preview, got: {out_lines}")
            self.assertFalse(any("row-99" in ln for ln in preview_lines), f"Expected huge output to be capped: {preview_lines}")
            trunc_notices = [ln for ln in preview_lines if "truncated in view" in ln]
            self.assertEqual(len(trunc_notices), 1, f"Expected single truncation notice, got: {preview_lines}")
            self.assertIn("Finished.", "".join(delta_chunks))

        # Headless stream-json & text
        def fake_stream_headless(model_spec, messages, env_path, system_prompt="", on_event=None, **kwargs):
            if on_event:
                on_event({"type": "tool_start", "command": "echo hi"})
                on_event({"type": "tool_output", "chunk": "hi\n"})
                on_event({"type": "tool_end", "exit_code": 0, "timed_out": False, "elapsed_ms": 15})
                on_event({"type": "delta", "text": "Done"})
            return {
                "ok": True,
                "provider": "openrouter",
                "model": model_spec,
                "reply": "Done",
                "elapsed_ms": 50,
                "tokens": 20,
                "input_tokens": 15,
                "output_tokens": 5,
                "cached_tokens": 0,
                "cache_write_tokens": None,
                "tool_rounds": 1,
                "tool_calls": 1,
                "usd": 0.0005,
                "finish_reason": "stop",
                "warning": "",
                "transcript_messages": None,
            }

        with tempfile.TemporaryDirectory() as td:
            sess_sj = self._make_session(Path(td))
            stdout_sj = io.StringIO()
            stderr_sj = io.StringIO()
            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream_headless):
                rc_sj = vela.run_headless(sess_sj, "go", output_format="stream-json", stdout=stdout_sj, stderr=stderr_sj)
            self.assertEqual(rc_sj, 0)
            events_sj = [json.loads(ln) for ln in stdout_sj.getvalue().splitlines() if ln.strip()]
            types_sj = [e.get("type") for e in events_sj]
            self.assertIn("tool_output", types_sj)
            self.assertIn("tool_end", types_sj)
            to_evt = next(e for e in events_sj if e.get("type") == "tool_output")
            te_evt = next(e for e in events_sj if e.get("type") == "tool_end")
            self.assertEqual(to_evt.get("chunk"), "hi\n")
            self.assertEqual(te_evt.get("elapsed_ms"), 15)

        with tempfile.TemporaryDirectory() as td:
            sess_txt = self._make_session(Path(td))
            stdout_txt = io.StringIO()
            stderr_txt = io.StringIO()
            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream_headless):
                rc_txt = vela.run_headless(sess_txt, "go", output_format="text", stdout=stdout_txt, stderr=stderr_txt)
            self.assertEqual(rc_txt, 0)
            self.assertEqual(stdout_txt.getvalue(), "Done\n")
            self.assertNotIn("hi", stdout_txt.getvalue())
            self.assertNotIn("tool_output", stdout_txt.getvalue())

    def test_surviving_reader_thread_cannot_emit_tool_output_after_tool_end(self) -> None:
        orig_join = threading.Thread.join

        def run_case(*, trigger_turn_timeout: bool) -> None:
            release_late = threading.Event()
            reader_started = threading.Event()
            events: list[dict[str, Any]] = []
            created_readers: list[threading.Thread] = []

            class FakeStdout:
                def __init__(self) -> None:
                    self._calls = 0

                def readline(self) -> str:
                    self._calls += 1
                    if self._calls == 1:
                        return "early\n"
                    if self._calls == 2:
                        reader_started.set()
                        release_late.wait(timeout=2.0)
                        return "late-after-end\n"
                    return ""

                def close(self) -> None:
                    pass

            fake_proc = mock.MagicMock()
            fake_proc.stdout = FakeStdout()
            fake_proc.poll.return_value = 0 if not trigger_turn_timeout else None

            def fake_wait(timeout: float | None = None) -> int:
                reader_started.wait(timeout=2.0)
                if trigger_turn_timeout:
                    raise providers.subprocess.TimeoutExpired(cmd="sleep", timeout=timeout or 0.1)
                return 0

            fake_proc.wait.side_effect = fake_wait

            def fast_join(self_thread: threading.Thread, timeout: float | None = None) -> None:
                if self_thread.name == "VelaBashReader":
                    created_readers.append(self_thread)
                    return
                orig_join(self_thread, timeout=timeout)

            with tempfile.TemporaryDirectory() as td:
                with (
                    mock.patch.object(providers.subprocess, "Popen", return_value=fake_proc),
                    mock.patch.object(providers, "_kill_process_tree", return_value=""),
                    mock.patch.object(threading.Thread, "join", fast_join),
                ):
                    if trigger_turn_timeout:
                        with self.assertRaises(TimeoutError):
                            providers._run_bash_tool(
                                "sleep 10",
                                Path(td),
                                timeout_seconds=120,
                                deadline=time.monotonic() + 0.2,
                                on_event=events.append,
                            )
                    else:
                        providers._run_bash_tool(
                            "echo early",
                            Path(td),
                            timeout_seconds=10,
                            on_event=events.append,
                        )

            # Now unblock the surviving reader thread after tool_end has already been emitted
            release_late.set()
            for t in created_readers:
                orig_join(t, timeout=2.0)

            end_idxs = [i for i, e in enumerate(events) if e.get("type") == "tool_end"]
            self.assertEqual(len(end_idxs), 1, f"Expected 1 tool_end, got: {events}")
            post_end = events[end_idxs[0] + 1 :]
            self.assertEqual(post_end, [], f"Unexpected events after tool_end: {post_end}")
            chunks = [e.get("chunk") for e in events if e.get("type") == "tool_output"]
            self.assertEqual(chunks, ["early\n"])

        run_case(trigger_turn_timeout=False)
        run_case(trigger_turn_timeout=True)


if __name__ == "__main__":
    unittest.main()
