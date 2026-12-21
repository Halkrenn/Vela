import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import providers
import vela


class _FakePopen:
    """Minimal Popen double for testing _stream_google_oauth without invoking agy."""

    def __init__(self, stdout_lines: list[str], stderr_text: str = "", returncode: int = 0) -> None:
        self.stdout = io.StringIO("".join(stdout_lines))
        self.stderr = io.StringIO(stderr_text)
        self.returncode = returncode

    def poll(self) -> int:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def terminate(self) -> None:
        pass


class _FakeHttpResponse:
    def __init__(self, lines: list[str]) -> None:
        self._raw = [line.encode("utf-8") for line in lines]

    def __iter__(self):
        return iter(self._raw)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class GoogleOAuthStreamingTests(unittest.TestCase):
    def test_thinking_only_empty_response_surfaces_diagnostic_and_stderr(self) -> None:
        events = [
            json.dumps({"event": "step_update", "step_update": {"step_type": "thinking", "text_delta": ""}}) + "\n",
            json.dumps({
                "event": "result",
                "result": {
                    "response": "",
                    "stop_reason": "max_tokens",
                    "usage": {"total_tokens": 1540},
                },
            }) + "\n",
        ]
        fake_proc = _FakePopen(events, stderr_text="warning: output budget exhausted\n", returncode=0)

        with mock.patch.object(providers, "find_agy_bin", return_value="agy"), \
             mock.patch.object(providers.subprocess, "Popen", return_value=fake_proc):
            res = providers._stream_google_oauth("gemini-helium-high", "hello", Path("."))

        self.assertEqual(res["reply"], "")
        self.assertEqual(res["tokens"], 1540)
        self.assertEqual(res.get("finish_reason"), "max_tokens")
        self.assertIn("output budget exhausted", res.get("warning", ""))

    def test_failed_turn_includes_json_error_and_stderr_details(self) -> None:
        events = [
            json.dumps({"event": "result", "result": {"is_error": True, "error": "Sandbox denied network access"}}) + "\n",
        ]
        fake_proc = _FakePopen(events, stderr_text="agy stderr detail\n", returncode=1)

        with mock.patch.object(providers, "find_agy_bin", return_value="agy"), \
             mock.patch.object(providers.subprocess, "Popen", return_value=fake_proc):
            with self.assertRaises(RuntimeError) as ctx:
                providers._stream_google_oauth("gemini-helium-high", "hello", Path("."))

        msg = str(ctx.exception)
        self.assertIn("Sandbox denied network access", msg)
        self.assertIn("agy stderr detail", msg)


class SseStreamingTests(unittest.TestCase):
    def test_openrouter_reasoning_only_truncation_reports_finish_reason(self) -> None:
        sse_lines = [
            'data: {"choices":[{"delta":{"reasoning":"pondering..."}}]}\n',
            'data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"total_tokens":8192}}\n',
            "data: [DONE]\n",
        ]
        env_path = Path("nonexistent.env")
        with mock.patch.object(providers, "_resolve_key", return_value="sk-test"), \
             mock.patch.object(providers.urllib.request, "urlopen", return_value=_FakeHttpResponse(sse_lines)):
            res = providers._stream_sse_api(
                "openrouter",
                "deepseek/deepseek-r1",
                [{"role": "user", "content": "hi"}],
                env_path,
            )

        self.assertEqual(res["reply"], "")
        self.assertEqual(res["tokens"], 8192)
        self.assertEqual(res.get("finish_reason"), "length")
        self.assertIn("reasoning", res.get("warning", "").lower())

    def test_gemini_api_max_tokens_and_block_reason_reported(self) -> None:
        sse_lines = [
            'data: {"candidates":[{"content":{"parts":[{"text":"partial answer"}]},"finishReason":"MAX_TOKENS"}],"usageMetadata":{"totalTokenCount":4096}}\n',
        ]
        env_path = Path("nonexistent.env")
        with mock.patch.object(providers, "_resolve_key", return_value="gem-test"), \
             mock.patch.object(providers.urllib.request, "urlopen", return_value=_FakeHttpResponse(sse_lines)):
            res = providers._stream_sse_api(
                "gemini_api",
                "gemini-2.5-pro",
                [{"role": "user", "content": "hi"}],
                env_path,
            )

        self.assertEqual(res["reply"], "partial answer")
        self.assertEqual(res["tokens"], 4096)
        self.assertEqual(res.get("finish_reason"), "MAX_TOKENS")

    def test_gemini_api_prompt_block_reason_reported(self) -> None:
        sse_lines = [
            'data: {"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"totalTokenCount":12}}\n',
        ]
        env_path = Path("nonexistent.env")
        with mock.patch.object(providers, "_resolve_key", return_value="gem-test"), \
             mock.patch.object(providers.urllib.request, "urlopen", return_value=_FakeHttpResponse(sse_lines)):
            res = providers._stream_sse_api(
                "gemini_api",
                "gemini-2.5-pro",
                [{"role": "user", "content": "hi"}],
                env_path,
            )

        self.assertEqual(res["reply"], "")
        self.assertEqual(res.get("finish_reason"), "SAFETY")

    def test_anthropic_api_max_tokens_stop_reason_reported(self) -> None:
        sse_lines = [
            'data: {"type":"message_start","message":{"usage":{"input_tokens":50}}}\n',
            'data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"hmm"}}\n',
            'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":4096}}\n',
        ]
        env_path = Path("nonexistent.env")
        with mock.patch.object(providers, "_resolve_key", return_value="ant-test"), \
             mock.patch.object(providers.urllib.request, "urlopen", return_value=_FakeHttpResponse(sse_lines)):
            res = providers._stream_sse_api(
                "anthropic_api",
                "claude-sonnet-4-5",
                [{"role": "user", "content": "hi"}],
                env_path,
            )

        self.assertEqual(res["reply"], "")
        self.assertEqual(res["tokens"], 4146)
        self.assertEqual(res.get("finish_reason"), "max_tokens")
        self.assertIn("thinking", res.get("warning", "").lower())

    def test_sse_error_event_includes_provider_message(self) -> None:
        sse_lines = [
            'data: {"error":{"message":"context length exceeded"}}\n',
        ]
        with mock.patch.object(providers.urllib.request, "urlopen", return_value=_FakeHttpResponse(sse_lines)):
            with self.assertRaises(RuntimeError) as ctx:
                list(providers._iter_sse_json("https://example.com", headers={}, payload={}))

        self.assertIn("context length exceeded", str(ctx.exception))


class SessionTurnWarningTests(unittest.TestCase):
    def _make_session(self, out_lines: list[str]) -> vela.VelaSession:
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(providers, "get_all_provider_statuses", return_value=[{"id": "google_oauth", "label": "Google", "authenticated": True}]):
            sess = vela.VelaSession(
                env_path=Path("nonexistent.env"),
                state_path=Path("nonexistent_state.json"),
                data_dir=Path(tmp.name) / "data",
                initial_model="google_oauth:gemini-helium-high",
                input_fn=lambda _: "",
                out_fn=out_lines.append,
                delta_fn=lambda _: None,
                stream_tty=False,
            )
            self.addCleanup(sess.close)
            return sess

    def test_empty_reply_prints_warning_alongside_token_meter(self) -> None:
        out_lines: list[str] = []
        sess = self._make_session(out_lines)
        fake_res = {
            "ok": True,
            "provider": "google_oauth",
            "model": "google_oauth:gemini-helium-high",
            "reply": "",
            "elapsed_ms": 1200,
            "billing": "oauth",
            "tokens": 900,
            "usd": 0.0,
            "rate_limit_used_pct": None,
            "finish_reason": "max_tokens",
            "warning": "Model spent output thinking without final text.",
        }
        with mock.patch.object(providers, "stream_model_messages", return_value=fake_res):
            sess._turn("explain this")

        joined = "\n".join(out_lines)
        self.assertIn("900 tok", joined)
        self.assertIn("[warning]", joined)
        self.assertIn("max_tokens", joined)
        self.assertIn("Model spent output thinking", joined)

    def test_truncated_nonempty_reply_prints_early_stop_warning(self) -> None:
        out_lines: list[str] = []
        sess = self._make_session(out_lines)
        fake_res = {
            "ok": True,
            "provider": "openrouter",
            "model": "openrouter:foo",
            "reply": "cut off mid sentence",
            "elapsed_ms": 500,
            "billing": "api_key",
            "tokens": 4096,
            "usd": 0.01,
            "rate_limit_used_pct": None,
            "finish_reason": "length",
            "warning": "",
        }
        with mock.patch.object(providers, "stream_model_messages", return_value=fake_res):
            sess._turn("write essay")

        joined = "\n".join(out_lines)
        self.assertIn("[warning]", joined)
        self.assertIn("length", joined)


if __name__ == "__main__":
    unittest.main()
