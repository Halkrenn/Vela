from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import providers
import vela
import vela_terminal


def _count_cache_control(obj: Any) -> int:
    if isinstance(obj, dict):
        count = 1 if "cache_control" in obj else 0
        for v in obj.values():
            count += _count_cache_control(v)
        return count
    if isinstance(obj, list):
        return sum(_count_cache_control(item) for item in obj)
    return 0


class TestOpenAICompat(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, {}, clear=False)
        self._env_patch.start()
        for k in (
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_COMPAT_BASE_URL",
            "OPENAI_COMPAT_API_KEY",
        ):
            os.environ.pop(k, None)
        providers.invalidate_model_cache()

    def tearDown(self) -> None:
        providers.invalidate_model_cache()
        self._env_patch.stop()

    def test_compat_endpoint_normalization(self) -> None:
        expected = (
            "http://localhost:11434/v1/chat/completions",
            "http://localhost:11434/v1/models",
        )
        for raw in (
            "http://localhost:11434/v1",
            "http://localhost:11434/v1/",
            "http://localhost:11434/v1/chat/completions",
            "  http://localhost:11434/v1/chat/completions/  ",
            "http://localhost:11434/v1/CHAT/COMPLETIONS",
        ):
            chat_url, models_url = providers._compat_endpoints(raw)
            self.assertEqual(chat_url.lower(), expected[0].lower(), raw)
            self.assertEqual(models_url.lower(), expected[1].lower(), raw)
            if raw.strip().rstrip("/").lower().endswith("/v1") or raw.strip().rstrip("/") == "http://localhost:11434/v1/chat/completions":
                self.assertEqual((chat_url, models_url), expected)

        with self.assertRaises(RuntimeError):
            providers._compat_endpoints("   ")

    def test_compat_works_without_api_key_and_omits_auth_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("OPENAI_COMPAT_BASE_URL=http://localhost:11434/v1\n", encoding="utf-8")

            statuses = {s["id"]: s for s in providers.get_all_provider_statuses(env_path)}
            self.assertIn("openai_compat", statuses)
            self.assertTrue(statuses["openai_compat"]["authenticated"])
            self.assertIn("http://localhost:11434/v1", statuses["openai_compat"]["detail"])

            self.assertEqual(
                vela.VelaSession._canonical("openai_compat:qwen2.5-coder"),
                "openai_compat:qwen2.5-coder",
            )

            captured: list[dict[str, Any]] = []

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                captured.append({"url": url, "headers": headers, "payload": payload})
                yield {"choices": [{"delta": {"content": "hello local"}, "finish_reason": "stop"}]}
                yield {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

            with mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse):
                res = providers._stream_sse_api(
                    "openai_compat",
                    "anthropic/claude-sonnet-4",
                    [{"role": "user", "content": "hi"}],
                    env_path,
                    system_prompt="Static sys prompt.",
                    cwd=Path(td),
                )

            self.assertEqual(res["reply"], "hello local")
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0]["url"], "http://localhost:11434/v1/chat/completions")
            self.assertNotIn("Authorization", captured[0]["headers"])
            self.assertEqual(_count_cache_control(captured[0]["payload"]), 0)
            for msg in captured[0]["payload"]["messages"]:
                self.assertIsInstance(msg["content"], str)

            # Also verify non-streaming call omits Authorization header
            with mock.patch.object(
                providers,
                "_http_json",
                return_value={"choices": [{"message": {"content": "sync ok"}}], "usage": {"total_tokens": 7}},
            ) as mock_http:
                call_res = providers.call_model_messages(
                    "openai_compat:qwen2.5-coder",
                    [{"role": "user", "content": "ping"}],
                    env_path,
                )
            self.assertEqual(call_res["provider"], "openai_compat")
            self.assertEqual(call_res["reply"], "sync ok")
            call_headers = mock_http.call_args.kwargs.get("headers") or {}
            self.assertNotIn("Authorization", call_headers)

    def test_compat_sends_bearer_token_when_key_present_and_handles_missing_models_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text(
                "OPENAI_COMPAT_BASE_URL=http://localhost:8000/v1\n"
                "OPENAI_COMPAT_API_KEY=secret-key\n",
                encoding="utf-8",
            )

            captured_headers: list[dict[str, str]] = []

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                captured_headers.append(headers)
                yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}

            with mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse):
                providers.stream_model_messages(
                    "openai_compat:my-model",
                    [{"role": "user", "content": "hi"}],
                    env_path,
                    cwd=Path(td),
                )

            self.assertEqual(len(captured_headers), 1)
            self.assertEqual(captured_headers[0].get("Authorization"), "Bearer secret-key")

            # _fetch_openai_compat_models sends Bearer token and returns [] on HTTP 404
            def fake_http_404(url: str, method: str = "GET", headers: dict[str, str] | None = None, payload=None, timeout_s: float = 15.0):
                captured_headers.append(headers or {})
                raise RuntimeError("HTTP 404: Not Found")

            with (
                mock.patch.object(providers, "_check_chatgpt_oauth_status", return_value={"id": "chatgpt_oauth", "label": "ChatGPT", "kind": "oauth", "installed": False, "authenticated": False, "detail": ""}),
                mock.patch.object(providers, "_check_google_oauth_status", return_value={"id": "google_oauth", "label": "Google", "kind": "oauth", "installed": False, "authenticated": False, "detail": ""}),
                mock.patch.object(providers, "_http_json", side_effect=fake_http_404),
            ):
                discovered = providers.discover_all_models(env_path, force_refresh=True)

            self.assertEqual(captured_headers[-1].get("Authorization"), "Bearer secret-key")
            self.assertEqual(discovered["models"], [])
            prov = {p["id"]: p for p in discovered["providers"]}
            self.assertTrue(prov["openai_compat"]["authenticated"])
            self.assertEqual(prov["openai_compat"]["count"], 0)
            self.assertIsNone(prov["openai_compat"]["error"])

            # Verify fallback resolution when only openai_compat is configured
            with (
                mock.patch.object(providers, "_check_chatgpt_oauth_status", return_value={"id": "chatgpt_oauth", "label": "ChatGPT", "kind": "oauth", "installed": False, "authenticated": False, "detail": ""}),
                mock.patch.object(providers, "_check_google_oauth_status", return_value={"id": "google_oauth", "label": "Google", "kind": "oauth", "installed": False, "authenticated": False, "detail": ""}),
            ):
                self.assertEqual(
                    providers._resolve_provider_and_slug("llama3.2", env_path),
                    ("openai_compat", "llama3.2"),
                )

            # Verify _fetch_openai_compat_models parses /models payload cleanly
            with mock.patch.object(
                providers,
                "_http_json",
                return_value={"data": [{"id": "qwen2.5-coder"}, {"id": "llama3.2"}]},
            ):
                models = providers._fetch_openai_compat_models(env_path)
            self.assertEqual(
                [m["id"] for m in models],
                ["openai_compat:qwen2.5-coder", "openai_compat:llama3.2"],
            )

    def test_compat_login_and_logout_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            state_path = Path(td) / ".vela_state.json"
            outputs: list[str] = []

            with (
                mock.patch.object(providers, "_check_chatgpt_oauth_status", return_value={"id": "chatgpt_oauth", "label": "ChatGPT", "kind": "oauth", "installed": False, "authenticated": False, "detail": ""}),
                mock.patch.object(providers, "_check_google_oauth_status", return_value={"id": "google_oauth", "label": "Google", "kind": "oauth", "installed": False, "authenticated": False, "detail": ""}),
                mock.patch.object(providers, "discover_all_models", return_value={"providers": [], "models": []}),
            ):
                session = vela.VelaSession(
                    env_path=env_path,
                    state_path=state_path,
                    cwd=Path(td),
                    input_fn=lambda _p: "http://localhost:11434/v1",
                    secret_fn=lambda _p: "",
                    out_fn=outputs.append,
                    stream_tty=False,
                    data_dir=Path(td) / "data",
                )
                try:
                    session._handle_login("compat")

                    saved = providers.read_env_dict(env_path)
                    self.assertEqual(saved.get("OPENAI_COMPAT_BASE_URL"), "http://localhost:11434/v1")
                    self.assertNotIn("OPENAI_COMPAT_API_KEY", saved)
                    self.assertTrue(any("/model openai_compat:" in line for line in outputs))

                    session._handle_logout("compat")
                    cleared = providers.read_env_dict(env_path)
                    self.assertNotIn("OPENAI_COMPAT_BASE_URL", cleared)
                    self.assertNotIn("OPENAI_COMPAT_API_KEY", cleared)
                    self.assertNotIn("OPENAI_COMPAT_BASE_URL", os.environ)
                    self.assertNotIn("OPENAI_COMPAT_API_KEY", os.environ)
                finally:
                    session.close()

        self.assertTrue(vela_terminal.account_text("openai_compat", {}).startswith("OpenAI-Compat"))


if __name__ == "__main__":
    unittest.main()
