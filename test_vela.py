from __future__ import annotations
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vela  # noqa: E402


class TestVelaSession(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env_path = Path(self.tmp.name) / ".env"
        self.state_path = Path(self.tmp.name) / ".vela_state.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_session(self, inputs: list[str] | None = None, secrets: list[str] | None = None, initial_model: str | None = None):
        in_iter = iter(inputs or [])
        sec_iter = iter(secrets or [])
        outputs: list[str] = []
        sess = vela.VelaSession(
            env_path=self.env_path,
            state_path=self.state_path,
            data_dir=Path(self.tmp.name) / "data",
            initial_model=initial_model,
            input_fn=lambda _p="": next(in_iter),
            secret_fn=lambda _p="": next(sec_iter),
            out_fn=lambda msg="": outputs.append(str(msg)),
        )
        self.addCleanup(sess.close)
        return sess, outputs

    def test_startup_and_chat_without_any_credentials(self) -> None:
        statuses = [
            {"id": "chatgpt_oauth", "label": "ChatGPT OAuth (Codex)", "kind": "oauth", "authenticated": False},
            {"id": "google_oauth", "label": "Google Gemini OAuth (AGY)", "kind": "oauth", "authenticated": False},
            {"id": "openrouter", "label": "OpenRouter API Key", "kind": "api_key", "authenticated": False},
        ]
        with mock.patch.object(vela.providers, "get_all_provider_statuses", return_value=statuses):
            sess, outputs = self._make_session()
            self.assertEqual(sess.model, "")
            keep_going = sess.handle_line("hello")
        self.assertTrue(keep_going)
        self.assertTrue(any("/login" in line for line in outputs))

    def test_login_menu_openrouter_oauth_and_key_paste(self) -> None:
        statuses_none = [
            {"id": "chatgpt_oauth", "label": "ChatGPT OAuth (Codex)", "kind": "oauth", "authenticated": False},
            {"id": "google_oauth", "label": "Google Gemini OAuth (AGY)", "kind": "oauth", "authenticated": False},
            {"id": "openrouter", "label": "OpenRouter API Key", "kind": "api_key", "authenticated": False},
        ]
        statuses_or = [
            {"id": "chatgpt_oauth", "label": "ChatGPT OAuth (Codex)", "kind": "oauth", "authenticated": False},
            {"id": "google_oauth", "label": "Google Gemini OAuth (AGY)", "kind": "oauth", "authenticated": False},
            {"id": "openrouter", "label": "OpenRouter API Key", "kind": "api_key", "authenticated": True},
        ]
        discovered_or = {
            "providers": statuses_or,
            "models": [{"id": "openrouter:openrouter/auto", "slug": "openrouter/auto", "name": "Auto", "provider": "openrouter"}],
        }
        with (
            mock.patch.object(vela.providers, "get_all_provider_statuses", side_effect=[statuses_none, statuses_or, statuses_or]),
            mock.patch.object(vela.providers, "login_openrouter_pkce", return_value="sk-or-v1-pkce") as m_pkce,
            mock.patch.object(vela.providers, "discover_all_models", return_value=discovered_or),
        ):
            sess, _ = self._make_session(inputs=["1", "2"], secrets=["sk-or-v1-pasted"])
            sess.handle_line("/login")
            m_pkce.assert_called_once()
            self.assertEqual(sess.model, "openrouter:openrouter/auto")

            with mock.patch.object(vela.providers, "write_env_keys") as m_write:
                sess.handle_line("/login")
                m_write.assert_called_once_with(self.env_path, {"OPENROUTER_API_KEY": "sk-or-v1-pasted"})

    def test_login_menu_chatgpt_and_google_oauth(self) -> None:
        statuses_none = [
            {"id": "chatgpt_oauth", "label": "ChatGPT OAuth (Codex)", "kind": "oauth", "authenticated": False},
            {"id": "google_oauth", "label": "Google Gemini OAuth (AGY)", "kind": "oauth", "authenticated": False},
            {"id": "openrouter", "label": "OpenRouter API Key", "kind": "api_key", "authenticated": False},
        ]
        statuses_chatgpt = [
            {"id": "chatgpt_oauth", "label": "ChatGPT OAuth (Codex)", "kind": "oauth", "authenticated": True},
            {"id": "google_oauth", "label": "Google Gemini OAuth (AGY)", "kind": "oauth", "authenticated": False},
            {"id": "openrouter", "label": "OpenRouter API Key", "kind": "api_key", "authenticated": False},
        ]
        statuses_google = [
            {"id": "chatgpt_oauth", "label": "ChatGPT OAuth (Codex)", "kind": "oauth", "authenticated": True},
            {"id": "google_oauth", "label": "Google Gemini OAuth (AGY)", "kind": "oauth", "authenticated": True},
            {"id": "openrouter", "label": "OpenRouter API Key", "kind": "api_key", "authenticated": False},
        ]
        disc_chatgpt = {
            "providers": statuses_chatgpt,
            "models": [{"id": "chatgpt_oauth:gpt-5.4", "slug": "gpt-5.4", "name": "GPT-5.4", "provider": "chatgpt_oauth"}],
        }
        disc_google = {
            "providers": statuses_google,
            "models": [
                {"id": "chatgpt_oauth:gpt-5.4", "slug": "gpt-5.4", "name": "GPT-5.4", "provider": "chatgpt_oauth"},
                {"id": "google_oauth:gemini-4-neon", "slug": "gemini-4-neon", "name": "Gemini 4 Neon", "provider": "google_oauth"},
            ],
        }
        with (
            mock.patch.object(vela.providers, "get_all_provider_statuses", side_effect=[statuses_none, statuses_chatgpt, statuses_google]),
            mock.patch.object(vela.providers, "run_interactive_cli_login", return_value=0) as m_cli,
            mock.patch.object(vela.providers, "discover_all_models", side_effect=[disc_chatgpt, disc_google]),
        ):
            sess, _ = self._make_session(inputs=["3", "4"])
            sess.handle_line("/login")
            m_cli.assert_called_with("chatgpt_oauth")
            self.assertEqual(sess.model, "chatgpt_oauth:gpt-5.4")

            sess.handle_line("/login")
            m_cli.assert_called_with("google_oauth")
            self.assertEqual(sess.model, "google_oauth:gemini-4-neon")

    def test_models_picker_and_multiturn_chat(self) -> None:
        statuses = [
            {"id": "chatgpt_oauth", "label": "ChatGPT OAuth (Codex)", "kind": "oauth", "authenticated": True},
            {"id": "google_oauth", "label": "Google Gemini OAuth (AGY)", "kind": "oauth", "authenticated": True},
            {"id": "openrouter", "label": "OpenRouter API Key", "kind": "api_key", "authenticated": False},
        ]
        discovered = {
            "providers": statuses,
            "models": [
                {"id": "chatgpt_oauth:gpt-5.4", "slug": "gpt-5.4", "name": "GPT-5.4", "provider": "chatgpt_oauth"},
                {"id": "google_oauth:gemini-4-neon", "slug": "gemini-4-neon", "name": "Gemini 4 Neon", "provider": "google_oauth"},
            ],
        }
        with (
            mock.patch.object(vela.providers, "get_all_provider_statuses", return_value=statuses),
            mock.patch.object(vela.providers, "discover_all_models", return_value=discovered),
        ):
            sess, _ = self._make_session(inputs=["1"], initial_model="chatgpt_oauth:gpt-5.4")
            sess.handle_line("/models gemini")
            self.assertEqual(sess.model, "google_oauth:gemini-4-neon")
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["model"], "google_oauth:gemini-4-neon")

            def fake_stream(model, msgs, env_path, **kwargs):
                on_event = kwargs.get("on_event")
                reply = "hi there" if len(msgs) == 1 else "still here"
                if on_event:
                    on_event({"type": "delta", "text": reply})
                return {"ok": True, "provider": "google_oauth", "model": model, "reply": reply, "elapsed_ms": 10}

            with mock.patch.object(
                vela.providers,
                "stream_model_messages",
                side_effect=fake_stream,
            ) as m_call:
                sess.handle_line("hello")
                sess.handle_line("second turn")
                second_msgs = m_call.call_args_list[1][0][1]
                self.assertEqual(len(second_msgs), 3)
                self.assertEqual([m["role"] for m in second_msgs], ["user", "assistant", "user"])

            out_before = len(sess.messages)
            keep = sess.handle_line("/model")
            self.assertTrue(keep)
            self.assertEqual(len(sess.messages), out_before)

            sess.handle_line("/clear")
            self.assertEqual(sess.messages, [])

    def test_streaming_turn_renders_incremental_deltas_tool_trace_and_meter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_path = root / ".env"
            env_path.write_text("", encoding="utf-8")
            state_path = root / ".vela_state.json"
            outputs: list[str] = []
            chunks: list[str] = []

            sess = vela.VelaSession(
                env_path=env_path,
                state_path=state_path,
                data_dir=root / "data",
                initial_model="chatgpt_oauth:gpt-6.3-astra",
                cwd=root,
                out_fn=outputs.append,
                delta_fn=chunks.append,
            )
            self.addCleanup(sess.close)

            def fake_stream(model, msgs, env_p, **kwargs):
                cb = kwargs["on_event"]
                cb({"type": "status", "text": "thinking"})
                cb({"type": "tool_start", "command": "dir /b"})
                cb({"type": "delta", "text": "All "})
                cb({"type": "delta", "text": "clear."})
                cb({"type": "usage", "total_tokens": 120})
                cb({"type": "rate_limit", "used_percent": 4})
                return {
                    "ok": True,
                    "provider": "chatgpt_oauth",
                    "model": model,
                    "reply": "All clear.",
                    "elapsed_ms": 420,
                    "tokens": 120,
                    "rate_limit_used_pct": 4,
                }

            with mock.patch.object(vela.providers, "stream_model_messages", side_effect=fake_stream):
                sess.handle_line("check directory")

            self.assertEqual(chunks, ["\nassistant (chatgpt_oauth:gpt-6.3-astra)> ", "All ", "clear.", "\n"])
            joined = "\n".join(outputs)
            self.assertIn("↳ $ dir /b", joined)
            self.assertIn("120 tok", joined)
            self.assertIn("session: 120 tok", joined)
            self.assertIn("96% quota left", joined)
            self.assertEqual(sess.session_tokens, 120)

    def test_cwd_mode_clear_and_keyboard_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "sub"
            sub.mkdir()
            env_path = root / ".env"
            env_path.write_text("", encoding="utf-8")
            state_path = root / ".vela_state.json"
            outputs: list[str] = []

            sess = vela.VelaSession(
                env_path=env_path,
                state_path=state_path,
                data_dir=root / "data",
                initial_model="chatgpt_oauth:gpt-6.3-astra",
                cwd=root,
                out_fn=outputs.append,
                delta_fn=lambda _s: None,
            )
            self.addCleanup(sess.close)

            sess.handle_line(f"/cwd {sub}")
            self.assertEqual(sess.cwd, sub)
            sess.handle_line("/cwd C:\\does_not_exist_99999")
            self.assertEqual(sess.cwd, sub)

            self.assertFalse(hasattr(sess, "sandbox"))
            sess.handle_line("/mode edit")
            self.assertIn("Unknown command", "\n".join(outputs))

            with mock.patch.object(vela.providers, "stream_model_messages", side_effect=KeyboardInterrupt):
                keep = sess.handle_line("long prompt")
            self.assertTrue(keep)
            self.assertEqual(sess.messages, [])
            self.assertIn("[interrupted]", "\n".join(outputs))
            self.assertFalse(sess.handle_line("/exit"))


if __name__ == "__main__":
    unittest.main()
