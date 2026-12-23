from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import providers
import vela


class TestCachingPrompt(unittest.TestCase):
    def _make_session(self, tmp: Path, model: str = "openrouter:test/model") -> tuple[vela.VelaSession, list[str]]:
        out: list[str] = []
        env_path = tmp / ".env"
        state_path = tmp / ".vela_state.json"
        data_dir = tmp / "data"
        cwd = tmp / "work"
        cwd.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(providers, "get_all_provider_statuses", return_value=[]):
            sess = vela.VelaSession(
                env_path=env_path,
                state_path=state_path,
                initial_model=model,
                cwd=cwd,
                out_fn=out.append,
                delta_fn=lambda _s: None,
                stream_tty=False,
                data_dir=data_dir,
            )
        return sess, out

    def test_runtime_prompt_is_byte_identical_across_cwds_and_transcripts(self) -> None:
        p1 = vela.build_runtime_prompt(Path("/a"), Path("/tmp/t1.json"))
        p2 = vela.build_runtime_prompt(Path("/b"), Path("/tmp/t2.json"))
        p3 = vela.build_runtime_prompt()
        self.assertEqual(p1, p2)
        self.assertEqual(p1, p3)
        self.assertIn("VELA_TRANSCRIPT", p1)
        self.assertIn("VELA_CWD", p1)
        for forbidden in ("/a", "/b", "t1.json", "t2.json", "[runtime:", "[session:"):
            self.assertNotIn(forbidden, p1)
        self.assertLessEqual(len(p1.split()), 160)

    def test_runtime_meter_includes_cached_tokens(self) -> None:
        with_cached = vela.format_runtime_meter(
            turn=2,
            context_chars=1500,
            last_tokens=12400,
            last_in=11200,
            last_out=1200,
            last_cached=9800,
            session_tokens=12400,
            session_usd=0.0123,
            last_elapsed_s=1.4,
        )
        self.assertIn("11,200 in [9,800 cached] / 1,200 out", with_cached)

        without_none = vela.format_runtime_meter(
            turn=2,
            context_chars=1500,
            last_tokens=12400,
            last_in=11200,
            last_out=1200,
            last_cached=None,
            session_tokens=12400,
            session_usd=0.0123,
            last_elapsed_s=1.4,
        )
        self.assertIn("11,200 in / 1,200 out", without_none)
        self.assertNotIn("cached", without_none)

        without_zero = vela.format_runtime_meter(
            turn=2,
            context_chars=1500,
            last_tokens=12400,
            last_in=11200,
            last_out=1200,
            last_cached=0,
            session_tokens=12400,
            session_usd=0.0123,
            last_elapsed_s=1.4,
        )
        self.assertIn("11,200 in / 1,200 out", without_zero)
        self.assertNotIn("cached", without_zero)

    def test_turn_persists_session_and_runtime_prefixes_keeping_system_prompt_static(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess, out = self._make_session(Path(td), model="openrouter:test/model")
            try:
                calls: list[dict[str, object]] = []

                def fake_stream(model_spec, messages, env_path, system_prompt="", **kwargs):
                    calls.append(
                        {
                            "model_spec": model_spec,
                            "messages": [dict(m) for m in messages],
                            "system_prompt": system_prompt,
                            "transcript_path": kwargs.get("transcript_path"),
                        }
                    )
                    idx = len(calls)
                    return {
                        "reply": f"reply-{idx}",
                        "tokens": 1000 * idx,
                        "input_tokens": 800 * idx,
                        "output_tokens": 200 * idx,
                        "cached_tokens": 500 if idx >= 2 else 0,
                        "usd": 0.001 * idx,
                        "elapsed_ms": 1200,
                        "finish_reason": "stop",
                    }

                with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream):
                    sess._turn("hello one")
                    sess._turn("hello two")
                    sess._turn("hello three")

                self.assertEqual(len(calls), 3)
                # Static system prompt across all 3 turns
                self.assertEqual(calls[0]["system_prompt"], calls[1]["system_prompt"])
                self.assertEqual(calls[1]["system_prompt"], calls[2]["system_prompt"])
                self.assertNotIn("[runtime:", str(calls[1]["system_prompt"]))
                self.assertNotIn("[session:", str(calls[0]["system_prompt"]))

                # Turn 1 user message starts with [session: ...] and stays byte-identical across turns
                t1_msg = calls[0]["messages"][0]["content"]
                self.assertTrue(t1_msg.startswith("[session: "))
                self.assertIn(f"cwd={sess.cwd}", t1_msg)
                self.assertIn(f"transcript={sess.transcript_path}", t1_msg)
                self.assertTrue(t1_msg.endswith("\n\nhello one"))
                self.assertEqual(calls[1]["messages"][0]["content"], t1_msg)
                self.assertEqual(calls[2]["messages"][0]["content"], t1_msg)

                # Turn 2 user message starts with [runtime: ...] and stays byte-identical in Turn 3
                t2_msg = calls[1]["messages"][2]["content"]
                self.assertTrue(t2_msg.startswith("[runtime: "))
                self.assertTrue(t2_msg.endswith("\n\nhello two"))
                self.assertEqual(calls[2]["messages"][2]["content"], t2_msg)

                # Turn 3 runtime meter reflects cached tokens from Turn 2
                t3_msg = calls[2]["messages"][4]["content"]
                self.assertTrue(t3_msg.startswith("[runtime: "))
                self.assertIn("[500 cached]", t3_msg)
                self.assertTrue(t3_msg.endswith("\n\nhello three"))

                # Terminal summary shows cached tokens when > 0
                joined_out = "\n".join(out)
                self.assertIn("[500 cached]", joined_out)
                self.assertEqual(sess.session_cached_tokens, 1000)

                # /usage reports cached tokens
                out.clear()
                sess.handle_line("/usage")
                self.assertIn("1,000 cached", "\n".join(out))
            finally:
                sess.close()

    def test_retry_strips_prior_runtime_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess, _ = self._make_session(Path(td), model="openrouter:test/model")
            try:
                calls: list[list[dict[str, str]]] = []

                def fake_stream(model_spec, messages, env_path, system_prompt="", **kwargs):
                    calls.append([dict(m) for m in messages])
                    return {
                        "reply": f"ok-{len(calls)}",
                        "tokens": 500,
                        "input_tokens": 400,
                        "output_tokens": 100,
                        "usd": 0.0,
                        "elapsed_ms": 500,
                        "finish_reason": "stop",
                    }

                with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream):
                    sess._turn("first prompt")
                    sess._turn("second prompt")
                    sess.handle_line("/retry")

                self.assertEqual(len(calls), 3)
                retried_content = calls[2][2]["content"]
                self.assertEqual(retried_content.count("[runtime: "), 1)
                self.assertNotIn("[session: ", retried_content)
                self.assertTrue(retried_content.endswith("\n\nsecond prompt"))
            finally:
                sess.close()

    def test_bash_tool_injects_vela_env_vars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            cwd = base / "ws"
            cwd.mkdir()
            transcript = base / "runtime" / "transcript-test.json"
            py_exe = sys.executable.replace("\\", "/")
            script = (
                "import json, os; "
                "print(json.dumps({'cwd': os.environ.get('VELA_CWD'), "
                "'transcript': os.environ.get('VELA_TRANSCRIPT')}))"
            )
            prefix = "& " if providers._is_windows() and providers.find_bash_bin() is None else ""
            cmd = f'{prefix}"{py_exe}" -c "{script}"'
            output = providers._run_bash_tool(cmd, cwd, timeout_seconds=30, transcript_path=transcript)
            self.assertIn("[exit_code: 0]", output, output)
            first_line = output.splitlines()[0].strip()
            parsed = json.loads(first_line)
            self.assertEqual(parsed["cwd"], str(cwd))
            self.assertEqual(parsed["transcript"], str(transcript))

    def test_codex_and_google_oauth_inject_vela_env_vars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            cwd = base / "ws"
            cwd.mkdir()
            transcript = base / "runtime" / "t.json"

            # CodexAppServerSession
            fake_proc = mock.MagicMock()
            fake_proc.poll.return_value = None
            fake_proc.stdout.readline.return_value = ""
            fake_proc.stdin = mock.MagicMock()
            with (
                mock.patch.object(providers, "find_codex_bin", return_value="codex"),
                mock.patch.object(providers.subprocess, "Popen", return_value=fake_proc) as popen_mock,
                mock.patch.object(providers.CodexAppServerSession, "_request", return_value={}),
            ):
                codex = providers.CodexAppServerSession(cwd=cwd, transcript_path=transcript)
                codex._ensure_proc()
                if codex._reader_thread is not None:
                    codex._reader_thread.join(timeout=1.0)
                env = popen_mock.call_args.kwargs.get("env")
                self.assertIsNotNone(env)
                self.assertEqual(env["VELA_CWD"], str(cwd))
                self.assertEqual(env["VELA_TRANSCRIPT"], str(transcript))

            # _stream_google_oauth
            fake_agy_proc = mock.MagicMock()
            fake_agy_proc.stdout.readline.return_value = ""
            fake_agy_proc.stderr.readline.return_value = ""
            fake_agy_proc.wait.return_value = 0
            with (
                mock.patch.object(providers, "find_agy_bin", return_value="agy"),
                mock.patch.object(providers.subprocess, "Popen", return_value=fake_agy_proc) as popen_mock,
            ):
                providers._stream_google_oauth(
                    "gemini-test",
                    "hi",
                    cwd=cwd,
                    transcript_path=transcript,
                )
                env = popen_mock.call_args.kwargs.get("env")
                self.assertIsNotNone(env)
                self.assertEqual(env["VELA_CWD"], str(cwd))
                self.assertEqual(env["VELA_TRANSCRIPT"], str(transcript))

    def test_turn1_retry_and_undo_preserve_session_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess, _ = self._make_session(Path(td), model="openrouter:test/model")
            try:
                calls: list[list[dict[str, str]]] = []

                def fake_stream(model_spec, messages, env_path, system_prompt="", **kwargs):
                    calls.append([dict(m) for m in messages])
                    return {
                        "reply": f"ok-{len(calls)}",
                        "tokens": 200,
                        "input_tokens": 150,
                        "output_tokens": 50,
                        "usd": 0.0,
                        "elapsed_ms": 300,
                        "finish_reason": "stop",
                    }

                with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream):
                    sess._turn("first prompt")
                    sess.handle_line("/retry")
                    sess.handle_line("/retry")
                    sess.handle_line("/undo")
                    sess._turn("replacement prompt")

                self.assertEqual(len(calls), 4)
                # First /retry of Turn 1 preserves [session: ...] and combines [runtime: ...]
                retry1 = calls[1][0]["content"]
                self.assertTrue(retry1.startswith("[session: "))
                self.assertIn(f"transcript={sess.transcript_path}", retry1)
                self.assertEqual(retry1.count("[session: "), 1)
                self.assertEqual(retry1.count("[runtime: "), 1)
                self.assertTrue(retry1.endswith("\n\nfirst prompt"))

                # Second /retry of Turn 1 strips stacked headers cleanly (still 1 of each)
                retry2 = calls[2][0]["content"]
                self.assertTrue(retry2.startswith("[session: "))
                self.assertEqual(retry2.count("[session: "), 1)
                self.assertEqual(retry2.count("[runtime: "), 1)
                self.assertTrue(retry2.endswith("\n\nfirst prompt"))

                # /undo of Turn 1 followed by a new Turn 1 preserves [session: ...]
                after_undo = calls[3][0]["content"]
                self.assertTrue(after_undo.startswith("[session: "))
                self.assertEqual(after_undo.count("[session: "), 1)
                self.assertTrue(after_undo.endswith("\n\nreplacement prompt"))
            finally:
                sess.close()

    def test_build_vela_env_clears_stale_transcript_when_none(self) -> None:
        with mock.patch.dict(os.environ, {"VELA_TRANSCRIPT": "/stale/transcript.json"}, clear=False):
            env_none = providers._build_vela_env(Path("/ws"), transcript_path=None)
            self.assertEqual(env_none["VELA_CWD"], str(Path("/ws")))
            self.assertNotIn("VELA_TRANSCRIPT", env_none)

            env_set = providers._build_vela_env(Path("/ws"), transcript_path=Path("/live/t.json"))
            self.assertEqual(env_set["VELA_TRANSCRIPT"], str(Path("/live/t.json")))


if __name__ == "__main__":
    unittest.main()
