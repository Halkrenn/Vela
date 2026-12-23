import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import providers


class _FakeSseResponse:
    def __init__(self, lines: list[str]) -> None:
        self._lines = [line.encode("utf-8") for line in lines]

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class BashToolExecutionTests(unittest.TestCase):
    def test_clamp_bash_timeout_handles_invalid_and_extreme_values(self) -> None:
        self.assertEqual(providers._clamp_bash_timeout(None), 120)
        self.assertEqual(providers._clamp_bash_timeout("abc"), 120)
        self.assertEqual(providers._clamp_bash_timeout(0), 1)
        self.assertEqual(providers._clamp_bash_timeout(-50), 1)
        self.assertEqual(providers._clamp_bash_timeout(9999999), 86400)
        self.assertEqual(providers._clamp_bash_timeout("45"), 45)

    def test_run_bash_tool_executes_in_cwd_emits_event_and_reports_exit_code(self) -> None:
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hello.txt").write_text("vela-shell", encoding="utf-8")
            out = providers._run_bash_tool("cat hello.txt", root, timeout_seconds=10, on_event=events.append)
        self.assertIn("vela-shell", out)
        self.assertIn("[exit_code: 0]", out)
        self.assertEqual(events[0], {"type": "tool_start", "command": "cat hello.txt"})
        self.assertEqual(events[-1]["type"], "tool_end")
        self.assertEqual(events[-1]["exit_code"], 0)
        self.assertFalse(events[-1]["timed_out"])

    def test_run_bash_tool_handles_timeout_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.stdout = io.StringIO("")
            proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="sleep", timeout=2), 0]
            out = providers._run_bash_tool("sleep 10", Path(tmp), timeout_seconds=2)
            proc.kill.assert_called_once()
        self.assertIn("[timed out after 2s]", out)

    def test_run_bash_tool_process_tree_cleanup_on_timeout_and_interrupt(self) -> None:
        # Windows: int pid triggers taskkill /T /F /PID on timeout.
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers._is_windows", return_value=True), \
             mock.patch("providers.find_bash_bin", return_value=None), \
             mock.patch("providers.subprocess.run") as m_run, \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.pid = 4242
            proc.stdout = io.StringIO("")
            proc.wait.side_effect = [
                subprocess.TimeoutExpired(cmd="hang", timeout=2),
                subprocess.TimeoutExpired(cmd="hang", timeout=5),
            ]
            out = providers._run_bash_tool("hang", Path(tmp), timeout_seconds=2)
            m_run.assert_called_once()
            self.assertEqual(m_run.call_args.args[0], ["taskkill", "/T", "/F", "/PID", "4242"])
            self.assertIn("[timed out after 2s]", out)

        # POSIX: start_new_session=True and os.killpg on KeyboardInterrupt, then re-raises.
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers._is_windows", return_value=False), \
             mock.patch("providers.find_bash_bin", return_value="/bin/bash"), \
             mock.patch("providers.os.killpg", create=True) as m_killpg, \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.pid = 5151
            proc.stdout = io.StringIO("")
            proc.wait.side_effect = [KeyboardInterrupt(), 0]
            with self.assertRaises(KeyboardInterrupt):
                providers._run_bash_tool("sleep 99", Path(tmp), timeout_seconds=10)
            self.assertTrue(m_popen.call_args.kwargs.get("start_new_session"))
            m_killpg.assert_called_once()
            self.assertEqual(m_killpg.call_args.args[0], 5151)

    def test_run_bash_tool_truncates_large_output_preserving_head_and_tail(self) -> None:
        big = "HEAD_MARKER_" + ("x" * 40_000) + "_TAIL_MARKER"
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.stdout = io.StringIO(big)
            proc.wait.return_value = 0
            proc.returncode = 0
            out = providers._run_bash_tool("big", Path(tmp))
        self.assertIn("HEAD_MARKER_", out)
        self.assertIn("_TAIL_MARKER", out)
        self.assertIn("truncated", out)
        self.assertLessEqual(len(out), providers.BASH_MAX_OUTPUT_CHARS + 200)

    def test_find_bash_bin_probes_windows_candidate_and_caches_failure(self) -> None:
        fake_bash = r"C:\Fake\Git\bin\bash.exe"
        with mock.patch("providers._is_windows", return_value=True), \
             mock.patch("providers._find_cli_bin", return_value=fake_bash), \
             mock.patch("providers._bash_probe_cache", {}), \
             mock.patch("providers.subprocess.run", side_effect=OSError("blocked")) as m_run:
            self.assertIsNone(providers.find_bash_bin())
            self.assertIsNone(providers.find_bash_bin())
            m_run.assert_called_once()

    def test_run_bash_tool_falls_back_to_powershell_when_bash_unavailable_on_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers.find_bash_bin", return_value=None), \
             mock.patch("providers._is_windows", return_value=True), \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.stdout = io.StringIO("ok\n")
            proc.wait.return_value = 0
            proc.returncode = 0
            out = providers._run_bash_tool("Write-Output ok", Path(tmp))
        cmd = m_popen.call_args.args[0]
        self.assertEqual(cmd, ["powershell.exe", "-NoProfile", "-Command", "Write-Output ok"])
        self.assertIn("ok", out)
        self.assertIn("[exit_code: 0]", out)


class TranscriptReloadTests(unittest.TestCase):
    def test_load_valid_transcript_rejects_corrupt_or_empty_files(self) -> None:
        self.assertIsNone(providers.load_valid_transcript(None))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing.json"
            self.assertIsNone(providers.load_valid_transcript(missing))

            bad = root / "bad.json"
            for raw in (
                "not-json",
                "{}",
                "[]",
                json.dumps([{"role": "system", "content": "x"}]),
                json.dumps([{"role": "user", "content": 123}]),
                json.dumps([{"role": "user", "content": "   "}]),
            ):
                bad.write_text(raw, encoding="utf-8")
                self.assertIsNone(providers.load_valid_transcript(bad), f"expected None for {raw!r}")

            valid = root / "valid.json"
            valid.write_text(
                json.dumps([
                    {"role": "USER", "content": "hi", "extra": "drop"},
                    {"role": "assistant", "content": "yo"},
                ]),
                encoding="utf-8",
            )
            self.assertEqual(
                providers.load_valid_transcript(valid),
                [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "yo"},
                ],
            )

            # UTF-16LE bytes must return None without raising UnicodeDecodeError.
            utf16 = root / "utf16.json"
            utf16.write_bytes(b"\xff\xfe" + json.dumps([{"role": "user", "content": "hi"}]).encode("utf-16-le"))
            self.assertIsNone(providers.load_valid_transcript(utf16))
            self.assertIsNone(providers._read_raw_transcript(utf16))

            # UTF-8 with BOM (e.g. PowerShell Set-Content -Encoding UTF8) loads cleanly.
            bom = root / "bom.json"
            bom.write_text(json.dumps([{"role": "user", "content": "bom-ok"}]), encoding="utf-8-sig")
            self.assertEqual(providers.load_valid_transcript(bom), [{"role": "user", "content": "bom-ok"}])

            # Blank assistant entries are skipped cleanly; blank user entries still fail.
            with_empty_assistant = root / "empty_assistant.json"
            with_empty_assistant.write_text(
                json.dumps([
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": ""},
                    {"role": "user", "content": "next"},
                ]),
                encoding="utf-8",
            )
            self.assertEqual(
                providers.load_valid_transcript(with_empty_assistant),
                [
                    {"role": "user", "content": "hi"},
                    {"role": "user", "content": "next"},
                ],
            )
            only_empty_assistant = root / "only_empty_assistant.json"
            only_empty_assistant.write_text(
                json.dumps([{"role": "assistant", "content": "   "}]),
                encoding="utf-8",
            )
            self.assertIsNone(providers.load_valid_transcript(only_empty_assistant))

    def test_sse_reload_reads_once_and_ignores_utf16le_rewrite(self) -> None:
        initial = [{"role": "user", "content": "start"}]
        pruned = [{"role": "user", "content": "pruned"}]

        def _make_urlopen():
            rounds = [
                _FakeSseResponse([
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"bash","arguments":"{\\"command\\":\\"edit\\"}"}}]}}]}\n',
                    'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n',
                    "data: [DONE]\n",
                ]),
                _FakeSseResponse([
                    'data: {"choices":[{"delta":{"content":"ok"}}]}\n',
                    'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
                    "data: [DONE]\n",
                ]),
            ]
            return lambda _req, timeout=None: rounds.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")
            tpath = root / "transcript.json"
            tpath.write_text(json.dumps(initial), encoding="utf-8")

            def _rewrite_valid(cmd, cwd, timeout_seconds=120, on_event=None, **kwargs):
                tpath.write_text(json.dumps(pruned), encoding="utf-8")
                return "ok\n[exit_code: 0]"

            with mock.patch("providers.urllib.request.urlopen", side_effect=_make_urlopen()), \
                 mock.patch("providers._run_bash_tool", side_effect=_rewrite_valid), \
                 mock.patch.object(providers, "load_valid_transcript", side_effect=AssertionError("should not re-read")):
                res = providers._stream_sse_api("openrouter", "test/model", initial, env_path, cwd=root, transcript_path=tpath)
            self.assertEqual(res["transcript_messages"][:1], pruned)
            self.assertEqual(res["transcript_messages"][1]["role"], "assistant")
            self.assertEqual(res["transcript_messages"][2]["role"], "tool")

            tpath.write_text(json.dumps(initial), encoding="utf-8")

            def _rewrite_utf16(cmd, cwd, timeout_seconds=120, on_event=None, **kwargs):
                tpath.write_bytes(b"\xff\xfe" + json.dumps(pruned).encode("utf-16-le"))
                return "ok\n[exit_code: 0]"

            with mock.patch("providers.urllib.request.urlopen", side_effect=_make_urlopen()), \
                 mock.patch("providers._run_bash_tool", side_effect=_rewrite_utf16):
                res_bad = providers._stream_sse_api("openrouter", "test/model", initial, env_path, cwd=root, transcript_path=tpath)
            self.assertEqual(res_bad["transcript_messages"][:1], initial)
            self.assertNotIn("pruned", json.dumps(res_bad["transcript_messages"]))

    def test_anthropic_and_gemini_coalesce_and_prepend_non_alternating_history(self) -> None:
        edited = [
            {"role": "assistant", "content": "summary 1"},
            {"role": "assistant", "content": "summary 2"},
            {"role": "user", "content": "q1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a1"},
        ]
        _, ant_msgs = providers._build_anthropic_messages(edited, "sys")
        self.assertEqual(
            ant_msgs,
            [
                {"role": "user", "content": "[conversation summary]"},
                {"role": "assistant", "content": "summary 1\n\nsummary 2"},
                {"role": "user", "content": "q1\n\nq2"},
                {"role": "assistant", "content": "a1"},
            ],
        )
        _, gem_contents = providers._build_gemini_contents(edited, "sys")
        self.assertEqual(
            gem_contents,
            [
                {"role": "user", "parts": [{"text": "[conversation summary]"}]},
                {"role": "model", "parts": [{"text": "summary 1\n\nsummary 2"}]},
                {"role": "user", "parts": [{"text": "q1\n\nq2"}]},
                {"role": "model", "parts": [{"text": "a1"}]},
            ],
        )
        self.assertEqual(providers._build_anthropic_messages([], "sys")[1], [])
        self.assertEqual(providers._build_gemini_contents([], "sys")[1], [])

        # Trailing assistant/model in edited transcript merges cleanly with active_suffix tool round.
        ant_captured: list[dict] = []
        ant_rounds = [
            _FakeSseResponse([
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_1","name":"bash","input":{}}}\n',
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"command\\":\\"edit\\"}"}}\n',
                'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}\n',
            ]),
            _FakeSseResponse([
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"done"}}\n',
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}\n',
            ]),
        ]
        gem_captured: list[dict] = []
        gem_rounds = [
            _FakeSseResponse([
                'data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"bash","args":{"command":"edit"}}}]}}]}\n',
            ]),
            _FakeSseResponse([
                'data: {"candidates":[{"content":{"parts":[{"text":"done"}]},"finishReason":"STOP"}]}\n',
            ]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("ANTHROPIC_API_KEY=a\nGEMINI_API_KEY=g\n", encoding="utf-8")
            tpath = root / "transcript.json"
            trailing_asst = [{"role": "assistant", "content": "condensed"}]

            def _write_trailing_asst(cmd, cwd, timeout_seconds=120, on_event=None, **kwargs):
                tpath.write_text(json.dumps(trailing_asst), encoding="utf-8")
                return "ok\n[exit_code: 0]"

            tpath.write_text(json.dumps([{"role": "user", "content": "go"}]), encoding="utf-8")
            with mock.patch("providers.urllib.request.urlopen", side_effect=lambda req, timeout=None: (ant_captured.append(json.loads(req.data.decode("utf-8"))), ant_rounds.pop(0))[1]), \
                 mock.patch("providers._run_bash_tool", side_effect=_write_trailing_asst):
                providers._stream_sse_api("anthropic_api", "claude-test", [{"role": "user", "content": "go"}], env_path, cwd=root, transcript_path=tpath)
            ant_r2_roles = [m["role"] for m in ant_captured[1]["messages"]]
            self.assertEqual(ant_r2_roles, ["user", "assistant", "user"])

            tpath.write_text(json.dumps([{"role": "user", "content": "go"}]), encoding="utf-8")
            with mock.patch("providers.urllib.request.urlopen", side_effect=lambda req, timeout=None: (gem_captured.append(json.loads(req.data.decode("utf-8"))), gem_rounds.pop(0))[1]), \
                 mock.patch("providers._run_bash_tool", side_effect=_write_trailing_asst):
                providers._stream_sse_api("gemini_api", "gemini-test", [{"role": "user", "content": "go"}], env_path, cwd=root, transcript_path=tpath)
            gem_r2_roles = [c["role"] for c in gem_captured[1]["contents"]]
            self.assertEqual(gem_r2_roles, ["user", "model", "user"])

    def test_sse_loop_reloads_edited_transcript_mid_turn(self) -> None:
        initial = [
            {"role": "user", "content": "old-turn-1"},
            {"role": "assistant", "content": "old-reply-1"},
            {"role": "user", "content": "old-turn-2"},
        ]
        pruned = [{"role": "user", "content": "pruned summary"}]

        def _make_urlopen(captured_payloads: list[dict]):
            rounds = [
                _FakeSseResponse([
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"bash","arguments":"{\\"command\\":\\"prune\\"}"}}]}}]}\n',
                    'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}\n',
                    "data: [DONE]\n",
                ]),
                _FakeSseResponse([
                    'data: {"choices":[{"delta":{"content":"After prune"}}]}\n',
                    'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}\n',
                    "data: [DONE]\n",
                ]),
            ]

            def _fake_urlopen(req, timeout=None):
                captured_payloads.append(json.loads(req.data.decode("utf-8")))
                return rounds.pop(0)

            return _fake_urlopen

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")
            tpath = root / "transcript.json"
            tpath.write_text(json.dumps(initial), encoding="utf-8")

            captured: list[dict] = []

            def _rewrite_valid(cmd, cwd, timeout_seconds=120, on_event=None, **kwargs):
                tpath.write_text(json.dumps(pruned), encoding="utf-8")
                return "pruned\n[exit_code: 0]"

            with mock.patch("providers.urllib.request.urlopen", side_effect=_make_urlopen(captured)), \
                 mock.patch("providers._run_bash_tool", side_effect=_rewrite_valid):
                res = providers.stream_model_messages(
                    "openrouter:test/model",
                    initial,
                    env_path,
                    cwd=root,
                    transcript_path=tpath,
                )

            self.assertEqual(res["reply"], "After prune")
            self.assertEqual(res["transcript_messages"][:1], pruned)
            self.assertEqual(res["transcript_messages"][1]["role"], "assistant")
            self.assertEqual(res["transcript_messages"][2]["role"], "tool")
            self.assertEqual(res["input_tokens"], 30)
            self.assertEqual(res["output_tokens"], 9)
            r2_msgs = captured[1]["messages"]
            self.assertEqual(r2_msgs[0], {"role": "user", "content": "pruned summary"})
            self.assertEqual(r2_msgs[1]["role"], "assistant")
            self.assertEqual(r2_msgs[2]["role"], "tool")
            self.assertNotIn("old-turn-1", json.dumps(r2_msgs))

            # Corrupting transcript.json mid-turn leaves history uncorrupted.
            tpath.write_text(json.dumps(initial), encoding="utf-8")
            captured_bad: list[dict] = []

            def _rewrite_corrupt(cmd, cwd, timeout_seconds=120, on_event=None, **kwargs):
                tpath.write_text("not-json", encoding="utf-8")
                return "oops\n[exit_code: 0]"

            with mock.patch("providers.urllib.request.urlopen", side_effect=_make_urlopen(captured_bad)), \
                 mock.patch("providers._run_bash_tool", side_effect=_rewrite_corrupt):
                res_bad = providers._stream_sse_api(
                    "openrouter",
                    "test/model",
                    initial,
                    env_path,
                    cwd=root,
                    transcript_path=tpath,
                )

            self.assertEqual(res_bad["transcript_messages"][:3], initial)
            self.assertEqual(captured_bad[1]["messages"][:3], initial)
            self.assertEqual(captured_bad[1]["messages"][3]["role"], "assistant")
            self.assertEqual(captured_bad[1]["messages"][4]["role"], "tool")


class SseBashLoopTests(unittest.TestCase):
    def test_openrouter_multi_round_bash_loop_and_malformed_args_recovery(self) -> None:
        captured: list[dict] = []
        rounds = [
            _FakeSseResponse([
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"bash","arguments":"{b"}}]}}]}\n',
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ad"}}]}}]}\n',
                'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"cost":0.001}}\n',
                "data: [DONE]\n",
            ]),
            _FakeSseResponse([
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","function":{"name":"bash","arguments":"{\\"command\\": \\"echo ok\\", "}}]}}]}\n',
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"timeout_seconds\\": 9}"}}]}}]}\n',
                'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":8,"total_tokens":28,"cost":0.002}}\n',
                "data: [DONE]\n",
            ]),
            _FakeSseResponse([
                'data: {"choices":[{"delta":{"content":"Done"}}]}\n',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":25,"total_tokens":125,"cost":0.003}}\n',
                "data: [DONE]\n",
            ]),
        ]

        def _fake_urlopen(req, timeout=None):
            captured.append(json.loads(req.data.decode("utf-8")))
            return rounds.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")
            with mock.patch("providers.urllib.request.urlopen", side_effect=_fake_urlopen), \
                 mock.patch("providers._run_bash_tool", return_value="ok\n[exit_code: 0]") as m_bash:
                res = providers._stream_sse_api(
                    "openrouter",
                    "test/model",
                    [{"role": "user", "content": "run echo"}],
                    env_path,
                    cwd=root,
                )

        self.assertEqual(res["reply"], "Done")
        self.assertGreaterEqual(res["input_tokens"], 100)
        self.assertGreaterEqual(res["output_tokens"], 25)
        self.assertEqual(res["input_tokens"], 130)
        self.assertEqual(res["output_tokens"], 38)
        self.assertEqual(res["tokens"], 168)
        self.assertAlmostEqual(res["usd"], 0.006)
        self.assertEqual(res["finish_reason"], "stop")
        m_bash.assert_called_once()
        self.assertEqual(m_bash.call_args.args[0], "echo ok")
        self.assertEqual(m_bash.call_args.args[1], root)
        self.assertEqual(m_bash.call_args.kwargs["timeout_seconds"], 9)

        tool_err_msgs = [m for m in captured[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(tool_err_msgs), 1)
        self.assertEqual(tool_err_msgs[0]["tool_call_id"], "call_1")
        self.assertIn("invalid JSON", tool_err_msgs[0]["content"])

        tool_ok_msgs = [m for m in captured[2]["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "call_2"]
        self.assertEqual(len(tool_ok_msgs), 1)
        self.assertIn("ok", tool_ok_msgs[0]["content"])

    def test_anthropic_multi_round_bash_loop(self) -> None:
        captured: list[dict] = []
        rounds = [
            _FakeSseResponse([
                'data: {"type":"message_start","message":{"usage":{"input_tokens":40}}}\n',
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tu_1","name":"bash","input":{}}}\n',
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"command\\":\\"pwd\\"}"}}\n',
                'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":12}}\n',
            ]),
            _FakeSseResponse([
                'data: {"type":"message_start","message":{"usage":{"input_tokens":60}}}\n',
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Finished"}}\n',
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}\n',
            ]),
        ]

        def _fake_urlopen(req, timeout=None):
            captured.append(json.loads(req.data.decode("utf-8")))
            return rounds.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("ANTHROPIC_API_KEY=ant-test\n", encoding="utf-8")
            with mock.patch("providers.urllib.request.urlopen", side_effect=_fake_urlopen), \
                 mock.patch("providers._run_bash_tool", return_value="/work\n[exit_code: 0]") as m_bash:
                res = providers._stream_sse_api(
                    "anthropic_api",
                    "claude-sonnet-4-5",
                    [{"role": "user", "content": "where am i"}],
                    env_path,
                    cwd=root,
                )

        self.assertEqual(res["reply"], "Finished")
        self.assertEqual(res["input_tokens"], 100)
        self.assertEqual(res["output_tokens"], 17)
        self.assertEqual(res["tokens"], 117)
        m_bash.assert_called_once()
        self.assertEqual(m_bash.call_args.args[0], "pwd")

        r2_msgs = captured[1]["messages"]
        self.assertEqual(r2_msgs[1]["role"], "assistant")
        self.assertEqual(
            r2_msgs[1]["content"],
            [{"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": "pwd"}}],
        )
        self.assertEqual(r2_msgs[2]["role"], "user")
        self.assertEqual(r2_msgs[2]["content"][0]["type"], "tool_result")
        self.assertEqual(r2_msgs[2]["content"][0]["tool_use_id"], "tu_1")
        self.assertIn("/work", r2_msgs[2]["content"][0]["content"])

    def test_gemini_multi_round_bash_loop_preserves_thought_signature(self) -> None:
        captured: list[dict] = []
        rounds = [
            _FakeSseResponse([
                'data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"bash","args":{"command":"ls"}},"thoughtSignature":"sig-abc"}]}}],"usageMetadata":{"promptTokenCount":30,"candidatesTokenCount":10,"totalTokenCount":40}}\n',
            ]),
            _FakeSseResponse([
                'data: {"candidates":[{"content":{"parts":[{"text":"Gem done"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":7,"totalTokenCount":57}}\n',
            ]),
        ]

        def _fake_urlopen(req, timeout=None):
            captured.append(json.loads(req.data.decode("utf-8")))
            return rounds.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("GEMINI_API_KEY=gem-test\n", encoding="utf-8")
            with mock.patch("providers.urllib.request.urlopen", side_effect=_fake_urlopen), \
                 mock.patch("providers._run_bash_tool", return_value="file.txt\n[exit_code: 0]") as m_bash:
                res = providers._stream_sse_api(
                    "gemini_api",
                    "gemini-2.5-pro",
                    [{"role": "user", "content": "list files"}],
                    env_path,
                    cwd=root,
                )

        self.assertEqual(res["reply"], "Gem done")
        self.assertEqual(res["input_tokens"], 80)
        self.assertEqual(res["output_tokens"], 17)
        self.assertEqual(res["tokens"], 97)
        m_bash.assert_called_once()
        self.assertEqual(m_bash.call_args.args[0], "ls")

        r2_contents = captured[1]["contents"]
        self.assertEqual(r2_contents[1]["role"], "model")
        self.assertEqual(r2_contents[1]["parts"][0]["thoughtSignature"], "sig-abc")
        self.assertEqual(r2_contents[1]["parts"][0]["functionCall"], {"name": "bash", "args": {"command": "ls"}})
        self.assertEqual(r2_contents[2]["role"], "user")
        self.assertEqual(r2_contents[2]["parts"][0]["functionResponse"]["name"], "bash")
        self.assertIn("file.txt", r2_contents[2]["parts"][0]["functionResponse"]["response"]["output"])


class OAuthYoloTests(unittest.TestCase):
    def _fake_agy_popen(self, stdout_lines: list[str], stderr_text: str = "", returncode: int = 0):
        import io

        proc = mock.Mock()
        proc.stdout = io.StringIO("".join(stdout_lines))
        proc.stderr = io.StringIO(stderr_text)
        proc.returncode = returncode
        proc.poll.return_value = returncode
        proc.wait.return_value = returncode
        return proc

    def test_ensure_agy_shell_agent_writes_minimal_profile_and_handles_oserror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agents_dir = root / "agents"
            name = providers._ensure_agy_shell_agent(agents_dir=agents_dir)
            self.assertEqual(name, "vela-shell")
            agent_file = agents_dir / "vela-shell.md"
            self.assertTrue(agent_file.is_file())
            content = agent_file.read_text(encoding="utf-8")
            self.assertIn("name: vela-shell", content)
            self.assertIn("tools:\n  - run_command", content)
            self.assertNotIn("transcript-", content)

            # Re-running keeps static profile unchanged and writes atomically (no leftover .tmp files).
            self.assertEqual(
                providers._ensure_agy_shell_agent(agents_dir=agents_dir),
                "vela-shell",
            )
            self.assertEqual(agent_file.read_text(encoding="utf-8"), content)
            self.assertEqual(list(agents_dir.glob("*.tmp")), [])

            # Corrupt UTF-16LE existing profile is overwritten cleanly without raising.
            agent_file.write_bytes(b"\xff\xfe" + "broken".encode("utf-16-le"))
            self.assertEqual(
                providers._ensure_agy_shell_agent(agents_dir=agents_dir),
                "vela-shell",
            )
            self.assertEqual(agent_file.read_text(encoding="utf-8"), content)

            # Passing a regular file path triggers OSError on mkdir and returns None.
            blocker = root / "not-a-dir"
            blocker.write_text("x", encoding="utf-8")
            self.assertIsNone(providers._ensure_agy_shell_agent(agents_dir=blocker))

    def test_stream_google_oauth_uses_yolo_agent_and_extracts_usage_and_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agents_dir = root / "agents"
            ok_lines = [
                json.dumps({"event": "step_update", "step_update": {"text_delta": "Hello"}}) + "\n",
                json.dumps({
                    "event": "result",
                    "result": {"usage": {"input_tokens": 120, "output_tokens": 45}},
                }) + "\n",
            ]
            ok_proc = self._fake_agy_popen(ok_lines, stderr_text="", returncode=0)
            events = []
            with mock.patch.object(providers, "find_agy_bin", return_value="agy"), \
                 mock.patch.object(providers.subprocess, "Popen", return_value=ok_proc) as m_popen:
                res = providers._stream_google_oauth(
                    "gemini-test",
                    "user msg",
                    root,
                    system_prompt="DYNAMIC_SESSION_PROMPT",
                    agents_dir=agents_dir,
                    on_event=events.append,
                )

            cmd = m_popen.call_args.args[0]
            self.assertIn("--disable-slash-commands", cmd)
            self.assertIn("--dangerously-skip-permissions", cmd)
            self.assertIn("--agent", cmd)
            self.assertEqual(cmd[cmd.index("--agent") + 1], "vela-shell")
            self.assertNotIn("--sandbox", cmd)
            self.assertNotIn("--mode", cmd)
            self.assertNotIn("plan", cmd)
            prompt_arg = cmd[cmd.index("-p") + 1]
            self.assertIn("DYNAMIC_SESSION_PROMPT", prompt_arg)
            self.assertIn("user msg", prompt_arg)
            agent_body = (agents_dir / "vela-shell.md").read_text(encoding="utf-8")
            self.assertNotIn("DYNAMIC_SESSION_PROMPT", agent_body)
            self.assertEqual(res["reply"], "Hello")
            self.assertEqual(res["input_tokens"], 120)
            self.assertEqual(res["output_tokens"], 45)
            self.assertEqual(res["tokens"], 165)

            long_err = "E" * 400
            fail_proc = self._fake_agy_popen([], stderr_text=long_err + "\n", returncode=1)
            with mock.patch.object(providers, "find_agy_bin", return_value="agy"), \
                 mock.patch.object(providers.subprocess, "Popen", return_value=fail_proc):
                with self.assertRaises(RuntimeError) as ctx:
                    providers._stream_google_oauth(
                        "gemini-test",
                        "user msg",
                        root,
                        system_prompt="DYNAMIC_SESSION_PROMPT",
                        agents_dir=agents_dir,
                    )
            self.assertIn(long_err, str(ctx.exception))

    def test_stream_google_oauth_falls_back_when_agent_write_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = self._fake_agy_popen(
                [json.dumps({"event": "step_update", "step_update": {"text_delta": "ok"}}) + "\n"]
            )
            with mock.patch.object(providers, "find_agy_bin", return_value="agy"), \
                 mock.patch.object(providers, "_ensure_agy_shell_agent", return_value=None), \
                 mock.patch.object(providers.subprocess, "Popen", return_value=proc) as m_popen:
                res = providers._stream_google_oauth(
                    "gemini-test",
                    "user msg",
                    root,
                    system_prompt="FALLBACK_SYS",
                    agents_dir=root / "agents",
                )
            cmd = m_popen.call_args.args[0]
            self.assertIn("--dangerously-skip-permissions", cmd)
            self.assertNotIn("--agent", cmd)
            self.assertNotIn("--sandbox", cmd)
            self.assertNotIn("--mode", cmd)
            prompt_arg = cmd[cmd.index("-p") + 1]
            self.assertIn("FALLBACK_SYS", prompt_arg)
            self.assertIn("user msg", prompt_arg)
            self.assertEqual(res["reply"], "ok")

    def test_stream_google_oauth_skips_default_agent_write_for_nonexistent_mock_bin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc1 = self._fake_agy_popen(
                [json.dumps({"event": "step_update", "step_update": {"text_delta": "ok"}}) + "\n"]
            )
            with mock.patch.object(providers, "find_agy_bin", return_value="agy"), \
                 mock.patch.object(providers, "_ensure_agy_shell_agent", return_value="vela-shell") as m_agent, \
                 mock.patch.object(providers.subprocess, "Popen", return_value=proc1) as m_popen:
                providers._stream_google_oauth("gemini-test", "user msg", root, system_prompt="SYS")
            m_agent.assert_not_called()
            cmd1 = m_popen.call_args.args[0]
            self.assertNotIn("--agent", cmd1)
            self.assertIn("SYS", cmd1[cmd1.index("-p") + 1])

            fake_bin = root / "agy.exe"
            fake_bin.write_text("", encoding="utf-8")
            proc2 = self._fake_agy_popen(
                [json.dumps({"event": "step_update", "step_update": {"text_delta": "ok"}}) + "\n"]
            )
            with mock.patch.object(providers, "find_agy_bin", return_value=str(fake_bin)), \
                 mock.patch.object(providers, "_ensure_agy_shell_agent", return_value="vela-shell") as m_agent, \
                 mock.patch.object(providers.subprocess, "Popen", return_value=proc2) as m_popen:
                providers._stream_google_oauth("gemini-test", "user msg", root, system_prompt="SYS")
            m_agent.assert_called_once_with(agents_dir=None)
            cmd2 = m_popen.call_args.args[0]
            self.assertIn("--agent", cmd2)
            self.assertIn("SYS", cmd2[cmd2.index("-p") + 1])

    def test_stream_model_messages_google_oauth_avoids_duplicating_system_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            with mock.patch.object(
                providers,
                "_stream_google_oauth",
                return_value={"reply": "hi", "tokens": 10, "input_tokens": 6, "output_tokens": 4},
            ) as m_stream:
                res = providers.stream_model_messages(
                    "google_oauth:gemini-test",
                    [{"role": "user", "content": "hello"}],
                    env_path,
                    system_prompt="SYS_PROMPT",
                    cwd=root,
                )
            self.assertEqual(m_stream.call_args.args[1], "hello")
            self.assertEqual(m_stream.call_args.kwargs["system_prompt"], "SYS_PROMPT")
            self.assertEqual(res["input_tokens"], 6)
            self.assertEqual(res["output_tokens"], 4)

    def test_codex_app_server_uses_yolo_base_instructions_and_extracts_io_tokens(self) -> None:
        from test_providers import _FakePipePopen

        starts = []

        def rpc(msg):
            method = msg.get("method")
            req_id = msg.get("id")
            if method == "initialize":
                return [{"id": req_id, "result": {}}]
            if method == "thread/start":
                starts.append(msg["params"])
                return [{"id": req_id, "result": {"thread": {"id": "thr_yolo"}}}]
            if method == "turn/start":
                return [
                    {"id": req_id, "result": {"turn": {"id": "turn_1"}}},
                    {"method": "item/agentMessage/delta", "params": {"delta": "Done"}},
                    {
                        "method": "thread/tokenUsage/updated",
                        "params": {"tokenUsage": {"total": {"totalTokens": 300, "inputTokens": 210, "outputTokens": 90}}},
                    },
                    {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
                ]
            return []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = providers.CodexAppServerSession(cwd=root)
            with mock.patch.object(providers, "find_codex_bin", return_value="fake-codex"), \
                 mock.patch.object(providers.subprocess, "Popen", return_value=_FakePipePopen(rpc)):
                res = session.run_turn("gpt-test", "hi", base_instructions="Be minimal")
                session.set_context(sandbox="read-only")
                self.assertEqual(session.thread_id, "thr_yolo")
                session.close()

        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["sandbox"], "danger-full-access")
        self.assertEqual(starts[0]["approvalPolicy"], "never")
        self.assertEqual(starts[0]["baseInstructions"], "Be minimal")
        self.assertEqual(starts[0]["config"], {"mcp_servers": {}})
        self.assertNotIn("developerInstructions", starts[0])
        self.assertNotIn("approvalsReviewer", starts[0])
        self.assertEqual(res["tokens"], 300)
        self.assertEqual(res["input_tokens"], 210)
        self.assertEqual(res["output_tokens"], 90)

    def test_oneshot_oauth_calls_use_yolo_flags(self) -> None:
        fake_res = mock.Mock(returncode=0, stdout="ok", stderr="")
        with mock.patch.object(providers, "find_codex_bin", return_value="codex"), \
             mock.patch.object(providers, "_run_cli", return_value=fake_res) as m_run:
            self.assertEqual(providers._call_chatgpt_oauth("gpt-test", "hi"), "ok")
        codex_cmd = m_run.call_args.args[0]
        self.assertEqual(codex_cmd[codex_cmd.index("-s") + 1], "danger-full-access")
        self.assertNotIn("read-only", codex_cmd)

        with mock.patch.object(providers, "find_agy_bin", return_value="agy"), \
             mock.patch.object(providers, "_run_cli", return_value=fake_res) as m_run:
            self.assertEqual(providers._call_google_oauth("gemini-test", "hi"), "ok")
        agy_cmd = m_run.call_args.args[0]
        self.assertIn("--dangerously-skip-permissions", agy_cmd)
        self.assertNotIn("--mode", agy_cmd)
        self.assertNotIn("plan", agy_cmd)


class HarnessSessionTests(unittest.TestCase):
    def _make_session(self, root: Path, model: str = "openai_api:gpt-test", out_lines: list[str] | None = None):
        import vela

        lines = out_lines if out_lines is not None else []
        with mock.patch.object(providers, "get_all_provider_statuses", return_value=[]):
            sess = vela.VelaSession(
                env_path=root / ".env",
                state_path=root / "state.json",
                data_dir=root / "data",
                cwd=root,
                initial_model=model,
                input_fn=lambda _p="": "",
                out_fn=lines.append,
                delta_fn=lambda _s: None,
                stream_tty=False,
            )
        self.addCleanup(sess.close)
        return sess, lines

    def test_build_runtime_prompt_content_and_length(self) -> None:
        import platform
        import sys
        import vela

        cwd = Path("/tmp/demo-workspace")
        tpath = Path("/tmp/vela-data/runtime/transcript-1-2.json")
        prompt = vela.build_runtime_prompt(cwd, tpath)
        words = prompt.split()
        self.assertGreaterEqual(len(words), 80)
        self.assertLessEqual(len(words), 220)
        # System prompt stays static for prefix caching; dynamic session info lives in format_session_header.
        self.assertIn("VELA_CWD", prompt)
        self.assertIn("VELA_TRANSCRIPT", prompt)
        self.assertNotIn(str(cwd), prompt)
        self.assertNotIn(str(tpath), prompt)
        self.assertIn("bash", prompt)
        self.assertIn("timeout_seconds", prompt)
        self.assertIn("Nothing else is decided for you", prompt)
        for marker in ("VELA_DONE", "VELA_CONTINUE", "VELA_BLOCKED"):
            self.assertNotIn(marker, prompt)
        header = vela.format_session_header(cwd, tpath)
        self.assertIn(str(cwd), header)
        self.assertIn(str(tpath), header)
        self.assertIn(f"os={platform.system()} ({sys.platform})", header)

    def test_session_transcript_utf16le_and_atomic_sync(self) -> None:
        import vela

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess, _ = self._make_session(root)

            def _write_utf16(model, msgs, env_p, **kwargs):
                sess.transcript_path.write_bytes(b"\xff\xfe" + json.dumps([{"role": "user", "content": "x"}]).encode("utf-16-le"))
                return {"reply": "ok"}

            with mock.patch.object(providers, "stream_model_messages", side_effect=_write_utf16):
                sess.handle_line("hello")
            self.assertEqual(len(sess.messages), 2)
            self.assertEqual(sess.messages[0]["role"], "user")
            self.assertTrue(sess.messages[0]["content"].startswith("[session: "))
            self.assertEqual(vela.strip_turn_prefixes(sess.messages[0]["content"]), "hello")
            self.assertEqual(sess.messages[1], {"role": "assistant", "content": "ok"})
            self.assertEqual(json.loads(sess.transcript_path.read_text(encoding="utf-8")), sess.messages)
            self.assertEqual(list(sess.transcript_path.parent.glob("*.tmp")), [])

            sess.transcript_path.write_bytes(b"\xff\xfe" + "bad".encode("utf-16-le"))
            self.assertIsNone(sess._read_transcript_text())

            with mock.patch("os.replace", wraps=providers.os.replace) as m_replace:
                sess._sync_transcript()
            m_replace.assert_called_once()

    def test_transcript_lifecycle_sync_reload_undo_trim_new_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess, _ = self._make_session(root)
            self.assertEqual(sess.transcript_path.parent, root / "data" / "runtime")
            self.assertFalse(sess.data_dir.exists())

            sess.handle_line("/doctor")
            self.assertFalse(sess.data_dir.exists())

            # Turn 1 creates transcript_path before calling provider, and syncs returned transcript_messages.
            pruned = [{"role": "user", "content": "compact summary"}]
            saw_during_turn = {}

            def _fake_turn1(model, msgs, env_p, **kwargs):
                saw_during_turn["exists"] = sess.transcript_path.exists()
                saw_during_turn["arg"] = kwargs.get("transcript_path")
                return {"reply": "ack", "tokens": 20, "input_tokens": 15, "output_tokens": 5, "transcript_messages": pruned}

            sess.codex_session = mock.Mock()
            with mock.patch.object(providers, "stream_model_messages", side_effect=_fake_turn1):
                sess.handle_line("first long prompt")
            self.assertTrue(saw_during_turn["exists"])
            self.assertEqual(saw_during_turn["arg"], sess.transcript_path)
            self.assertEqual(sess.messages, [*pruned, {"role": "assistant", "content": "ack"}])
            sess.codex_session.reset_thread.assert_called()
            self.assertEqual(json.loads(sess.transcript_path.read_text(encoding="utf-8")), sess.messages)

            # Turn 2 edits transcript_path directly on disk (no transcript_messages key).
            sess.codex_session.reset_thread.reset_mock()
            disk_edit = [{"role": "user", "content": "disk-rewritten"}]

            def _fake_turn2(model, msgs, env_p, **kwargs):
                sess.transcript_path.write_text(json.dumps(disk_edit), encoding="utf-8")
                return {"reply": "reloaded"}

            with mock.patch.object(providers, "stream_model_messages", side_effect=_fake_turn2):
                sess.handle_line("second prompt")
            self.assertEqual(sess.messages, [*disk_edit, {"role": "assistant", "content": "reloaded"}])
            sess.codex_session.reset_thread.assert_called()
            self.assertEqual(json.loads(sess.transcript_path.read_text(encoding="utf-8")), sess.messages)

            # Corrupt edit on disk is ignored and restored.
            sess.codex_session.reset_thread.reset_mock()
            before_corrupt = list(sess.messages)

            def _fake_corrupt(model, msgs, env_p, **kwargs):
                sess.transcript_path.write_text("{broken", encoding="utf-8")
                return {"reply": "safe"}

            import vela

            with mock.patch.object(providers, "stream_model_messages", side_effect=_fake_corrupt):
                sess.handle_line("third prompt")
            self.assertEqual(sess.messages[:2], before_corrupt)
            self.assertEqual(sess.messages[2]["role"], "user")
            self.assertTrue(sess.messages[2]["content"].startswith("[runtime: "))
            self.assertEqual(vela.strip_turn_prefixes(sess.messages[2]["content"]), "third prompt")
            self.assertEqual(sess.messages[3], {"role": "assistant", "content": "safe"})
            sess.codex_session.reset_thread.assert_not_called()
            self.assertEqual(json.loads(sess.transcript_path.read_text(encoding="utf-8")), sess.messages)

            # /trim and /undo keep transcript_path synchronized.
            sess.handle_line("/trim 1")
            self.assertEqual(len(sess.messages), 2)
            self.assertEqual(json.loads(sess.transcript_path.read_text(encoding="utf-8")), sess.messages)
            sess.handle_line("/undo")
            self.assertEqual(sess.messages, [])
            self.assertFalse(sess.transcript_path.exists())

            # /new and close() delete transcript_path.
            with mock.patch.object(providers, "stream_model_messages", return_value={"reply": "hi"}):
                sess.handle_line("again")
            self.assertTrue(sess.transcript_path.exists())
            sess.handle_line("/new")
            self.assertFalse(sess.transcript_path.exists())

            with mock.patch.object(providers, "stream_model_messages", return_value={"reply": "hi"}):
                sess.handle_line("closing soon")
            self.assertTrue(sess.transcript_path.exists())
            sess.close()
            self.assertFalse(sess.transcript_path.exists())

    def test_runtime_meter_fed_on_turn_two_and_rendered_with_io_breakdown(self) -> None:
        import vela

        meter_text = vela.format_runtime_meter(
            turn=2,
            context_chars=1234,
            last_tokens=13974,
            last_in=13950,
            last_out=24,
            session_tokens=13974,
            session_usd=0.0125,
            last_elapsed_s=1.4,
        )
        self.assertIn("13,974 tok (13,950 in / 24 out)", meter_text)
        self.assertIn("1,234", meter_text)
        self.assertIn("turn=2", meter_text)

        # API model: system_prompt stays static; meter persisted on turn-2 user input.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            api_sess, out = self._make_session(root, model="openrouter:demo/model")
            res1 = {
                "reply": "first reply",
                "tokens": 13974,
                "input_tokens": 13950,
                "output_tokens": 24,
                "usd": 0.0125,
                "elapsed_ms": 1400,
            }
            with mock.patch.object(providers, "stream_model_messages", side_effect=[res1, {"reply": "second reply", "tokens": 50}]) as m_stream:
                api_sess.handle_line("one")
                api_sess.handle_line("two")

            self.assertIn("13,974 tok (13,950 in / 24 out)", "\n".join(out))
            self.assertEqual(
                m_stream.call_args_list[0].kwargs["system_prompt"],
                m_stream.call_args_list[1].kwargs["system_prompt"],
            )
            self.assertNotIn("[runtime:", m_stream.call_args_list[1].kwargs["system_prompt"])
            turn2_api_user = m_stream.call_args_list[1].args[1][-1]["content"]
            self.assertIn("13,974 tok (13,950 in / 24 out)", turn2_api_user)
            self.assertEqual(vela.strip_turn_prefixes(turn2_api_user), "two")
            self.assertAlmostEqual(api_sess.session_usd, 0.0125)
            self.assertEqual(api_sess.turn_count, 2)

        # Codex model: baseInstructions stays stable; meter persisted on turn-2 user input.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cx_sess, _ = self._make_session(root, model="chatgpt_oauth:gpt-test")
            res1 = {
                "reply": "codex one",
                "tokens": 13974,
                "input_tokens": 13950,
                "output_tokens": 24,
                "elapsed_ms": 800,
            }
            with mock.patch.object(providers, "stream_model_messages", side_effect=[res1, {"reply": "codex two"}]) as m_stream:
                cx_sess.handle_line("alpha")
                cx_sess.handle_line("beta")

            sys1 = m_stream.call_args_list[0].kwargs["system_prompt"]
            sys2 = m_stream.call_args_list[1].kwargs["system_prompt"]
            self.assertEqual(sys1, sys2)
            self.assertNotIn("[runtime:", sys2)
            turn2_user = m_stream.call_args_list[1].args[1][-1]["content"]
            self.assertIn("13,974 tok (13,950 in / 24 out)", turn2_user)
            self.assertTrue(turn2_user.endswith("beta"))
            self.assertEqual(vela.strip_turn_prefixes(cx_sess.messages[2]["content"]), "beta")

    def test_commands_removed_and_plan_review_cwd_behavior(self) -> None:
        import re
        import sys
        from vela_commands import COMMANDS, PREFIXES

        self.assertNotIn("mode", COMMANDS)
        self.assertNotIn("persist", COMMANDS)

        out = subprocess.check_output(
            [sys.executable, "vela.py", "--commands"],
            cwd=Path(__file__).resolve().parent,
            text=True,
        )
        self.assertIsNone(re.search(r"(?m)^\s*/mode\b", out))
        self.assertIsNone(re.search(r"(?m)^\s*/persist\b", out))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            other = root / "other"
            other.mkdir()
            sess, lines = self._make_session(root)
            with mock.patch.object(providers, "stream_model_messages", return_value={"reply": "ok"}) as m_stream:
                sess.handle_line("/plan ship it")
                sess.handle_line("/review diff")
                sess.handle_line(f"/cwd {other}")

            import vela

            self.assertTrue(vela.strip_turn_prefixes(m_stream.call_args_list[0].args[1][0]["content"]).startswith(PREFIXES["plan"]))
            self.assertTrue(vela.strip_turn_prefixes(m_stream.call_args_list[1].args[1][-1]["content"]).startswith(PREFIXES["review"]))
            self.assertNotIn("sandbox", m_stream.call_args_list[0].kwargs)
            self.assertNotIn("sandbox", m_stream.call_args_list[1].kwargs)
            self.assertEqual(sess.cwd, other.resolve())
            self.assertNotIn("read-only", "\n".join(lines).lower())

    def test_missing_usage_metadata_omits_zero_token_meter(self) -> None:
        events: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")
            sse_no_usage = _FakeSseResponse([
                'data: {"choices":[{"delta":{"content":"No usage"}}]}\n',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
                "data: [DONE]\n",
            ])
            with mock.patch("providers.urllib.request.urlopen", return_value=sse_no_usage):
                res = providers._stream_sse_api(
                    "openrouter",
                    "test/model",
                    [{"role": "user", "content": "hi"}],
                    env_path,
                    cwd=root,
                    on_event=events.append,
                )
            self.assertIsNone(res["tokens"])
            self.assertIsNone(res["input_tokens"])
            self.assertIsNone(res["output_tokens"])
            self.assertFalse(any(e.get("type") == "usage" for e in events))

            # Also verify total-only usage does not fabricate 0 in / 0 out.
            total_events: list[dict] = []
            sse_total_only = _FakeSseResponse([
                'data: {"choices":[{"delta":{"content":"Total only"}}]}\n',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":42}}\n',
                "data: [DONE]\n",
            ])
            with mock.patch("providers.urllib.request.urlopen", return_value=sse_total_only):
                res_total = providers._stream_sse_api(
                    "openrouter",
                    "test/model",
                    [{"role": "user", "content": "hi"}],
                    env_path,
                    cwd=root,
                    on_event=total_events.append,
                )
            self.assertEqual(res_total["tokens"], 42)
            self.assertIsNone(res_total["input_tokens"])
            self.assertIsNone(res_total["output_tokens"])
            usage_evt = next(e for e in total_events if e.get("type") == "usage")
            self.assertNotIn("input_tokens", usage_evt)
            self.assertNotIn("output_tokens", usage_evt)

            # VelaSession omits token counts for both None and stale (None, 0, 0) payloads.
            sess, out = self._make_session(root, model="openrouter:demo/model")
            payloads = [
                {"reply": "ok1", "tokens": None, "input_tokens": 0, "output_tokens": 0, "elapsed_ms": 200},
                {"reply": "ok2", "tokens": None, "input_tokens": None, "output_tokens": None, "elapsed_ms": 300},
                {"reply": "ok3", "tokens": 10, "input_tokens": 7, "output_tokens": 3, "elapsed_ms": 100},
            ]
            with mock.patch.object(providers, "stream_model_messages", side_effect=payloads) as m_stream:
                sess.handle_line("first")
                sess.handle_line("second")
                sess.handle_line("third")

            joined = "\n".join(out)
            self.assertEqual(out[0], "[0.2s]\n")
            self.assertEqual(out[1], "[0.3s]\n")
            self.assertNotIn("0 in / 0 out", joined)
            self.assertNotIn("last=", m_stream.call_args_list[1].kwargs["system_prompt"])
            self.assertNotIn("last=", m_stream.call_args_list[2].kwargs["system_prompt"])
            self.assertIn("10 tok (7 in / 3 out)", joined)
