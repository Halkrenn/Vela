from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import providers
import vela
import vela_commands

# Minimal valid 1x1 transparent PNG
ONE_PX_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
ONE_PX_PNG_B64 = base64.b64encode(ONE_PX_PNG).decode("ascii")


class TestImages(unittest.TestCase):
    def _make_session(
        self,
        tmp: Path,
        model: str = "openrouter:test/model",
        env_text: str = "OPENROUTER_API_KEY=sk-test\n",
    ) -> tuple[vela.VelaSession, list[str]]:
        out: list[str] = []
        env_path = tmp / ".env"
        if env_text:
            env_path.write_text(env_text, encoding="utf-8")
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

    def _write_png(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(ONE_PX_PNG)
        return path

    def test_image_validation_errors(self) -> None:
        self.assertEqual(
            providers.SUPPORTED_IMAGE_MIMES,
            {"image/png", "image/jpeg", "image/webp", "image/gif"},
        )
        self.assertEqual(providers.MAX_IMAGE_BYTES, 20 * 1024 * 1024)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()

            # Missing path
            missing = base / "does_not_exist.png"
            with self.assertRaises(ValueError) as ctx:
                providers.validate_image_path(missing)
            self.assertIn("not found", str(ctx.exception).lower())

            # Unsupported extension / MIME
            txt = base / "notes.txt"
            txt.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                providers.validate_image_path(txt)
            self.assertIn("image/png", str(ctx.exception))

            # Empty 0-byte file
            empty = base / "empty.png"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError) as ctx:
                providers.validate_image_path(empty)
            self.assertIn("empty", str(ctx.exception).lower())

            # Oversized (> 20 MB) file using mocked stat().st_size
            big = self._write_png(base / "big.png")
            real_stat = Path.stat

            class FakeStat:
                def __init__(self, st: os.stat_result) -> None:
                    self.st_mode = st.st_mode
                    self.st_size = providers.MAX_IMAGE_BYTES + 1

            def fake_stat(self_path: Path, *args: Any, **kwargs: Any) -> Any:
                st = real_stat(self_path, *args, **kwargs)
                if self_path.resolve() == big.resolve():
                    return FakeStat(st)
                return st

            with mock.patch.object(Path, "stat", fake_stat):
                with self.assertRaises(ValueError) as ctx:
                    providers.validate_image_path(big)
                self.assertIn("20 MB", str(ctx.exception))

            # Valid .webp succeeds even if Windows mimetypes omits .webp
            webp = base / "pic.webp"
            webp.write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
            with mock.patch("mimetypes.guess_type", return_value=(None, None)):
                info = providers.validate_image_path("pic.webp", cwd=base)
            self.assertEqual(info, {"path": str(webp.resolve()), "mime": "image/webp"})
            self.assertNotIn("data_b64", info)

            # load_image_attachment adds data_b64
            png = self._write_png(base / "ok.png")
            loaded = providers.load_image_attachment("ok.png", cwd=base)
            self.assertEqual(
                loaded,
                {"path": str(png.resolve()), "mime": "image/png", "data_b64": ONE_PX_PNG_B64},
            )

    def test_provider_image_encoding_openai_anthropic_gemini_and_oauth(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            png = self._write_png(Path(td).resolve() / "tiny.png")
            msgs = [
                {
                    "role": "user",
                    "content": "Describe this image",
                    "images": [{"path": str(png), "mime": "image/png"}],
                }
            ]

            # OpenAI / OpenRouter / openai_compat
            oa_msgs = providers._build_openai_messages(msgs, "sys prompt")
            user_oa = oa_msgs[-1]
            self.assertEqual(user_oa["role"], "user")
            self.assertIsInstance(user_oa["content"], list)
            self.assertEqual(user_oa["content"][0], {"type": "text", "text": "Describe this image"})
            self.assertEqual(
                user_oa["content"][1],
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{ONE_PX_PNG_B64}"},
                },
            )

            # OpenRouter Claude cache handles multipart image+text content safely
            cached_or = providers._apply_openrouter_claude_cache(oa_msgs, "anthropic/claude-sonnet-4")
            self.assertEqual(cached_or[0]["content"][0]["cache_control"], {"type": "ephemeral"})
            self.assertEqual(cached_or[-1]["content"][0]["cache_control"], {"type": "ephemeral"})
            self.assertNotIn("cache_control", cached_or[-1]["content"][1])

            # Anthropic
            sys_parts, ant_msgs = providers._build_anthropic_messages(msgs, "sys prompt")
            self.assertEqual(sys_parts, ["sys prompt"])
            user_ant = ant_msgs[-1]
            self.assertEqual(user_ant["role"], "user")
            self.assertEqual(
                user_ant["content"],
                [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": ONE_PX_PNG_B64,
                        },
                    },
                    {"type": "text", "text": "Describe this image"},
                ],
            )
            _, _, cached_ant_msgs = providers._apply_anthropic_cache_breakpoints(
                sys_parts, [{"name": "bash"}], ant_msgs
            )
            self.assertEqual(cached_ant_msgs[-1]["content"][-1]["cache_control"], {"type": "ephemeral"})

            # Gemini API
            gem_sys, gem_contents = providers._build_gemini_contents(msgs, "sys prompt")
            self.assertEqual(gem_sys, ["sys prompt"])
            self.assertEqual(
                gem_contents[-1],
                {
                    "role": "user",
                    "parts": [
                        {"inlineData": {"mimeType": "image/png", "data": ONE_PX_PNG_B64}},
                        {"text": "Describe this image"},
                    ],
                },
            )

            # OAuth CLI text formatting
            cli_prompt = providers.format_messages_for_cli(msgs, system_prompt="")
            self.assertIn(f"[attached image: {png}]", cli_prompt)
            self.assertNotIn(ONE_PX_PNG_B64, cli_prompt)

            # OAuth ChatGPT live thread reuse includes attached image note
            fake_codex = mock.Mock()
            fake_codex.thread_id = "thr_1"
            fake_codex.model_slug = "gpt-5"
            fake_codex.base_instructions = "sys"
            fake_codex.run_turn.return_value = {"reply": "seen", "tokens": 1}
            with mock.patch.object(providers, "_resolve_provider_and_slug", return_value=("chatgpt_oauth", "gpt-5")):
                providers.stream_model_messages(
                    "chatgpt_oauth:gpt-5",
                    msgs,
                    Path(td) / ".env",
                    system_prompt="sys",
                    cwd=Path(td),
                    codex_session=fake_codex,
                )
            sent_prompt = fake_codex.run_turn.call_args.args[1]
            self.assertIn(f"[attached image: {png}]", sent_prompt)

    def test_transcript_stores_path_ref_not_base64(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            sess, _ = self._make_session(base)
            png = self._write_png(sess.cwd / "shot.png")
            seen_transcript_text: dict[str, str] = {}

            def fake_stream(model_spec, messages, env_path, system_prompt="", on_event=None, **kwargs):
                seen_transcript_text["raw"] = sess.transcript_path.read_text(encoding="utf-8")
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": model_spec,
                    "reply": "Looks like a 1px image.",
                    "elapsed_ms": 50,
                    "tokens": 10,
                    "input_tokens": 5,
                    "output_tokens": 5,
                    "cached_tokens": 0,
                    "usd": 0.0,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            sess.handle_line(f'/attach "{png}"')
            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream):
                sess._turn("What is this?")

            raw = seen_transcript_text["raw"]
            self.assertNotIn("data_b64", raw)
            self.assertNotIn(ONE_PX_PNG_B64, raw)
            data = json.loads(raw)
            self.assertEqual(data[0]["images"], [{"path": str(png.resolve()), "mime": "image/png"}])

            # Persisted transcript after turn also keeps lightweight ref only
            after_raw = sess.transcript_path.read_text(encoding="utf-8")
            self.assertNotIn("data_b64", after_raw)
            self.assertNotIn(ONE_PX_PNG_B64, after_raw)
            after_data = json.loads(after_raw)
            self.assertEqual(after_data[0]["images"], [{"path": str(png.resolve()), "mime": "image/png"}])

            # Valid canonical transcript round-trip
            self.assertIsNotNone(providers.parse_valid_transcript(after_raw))
            sess.close()

    def test_attach_command_and_headless_image_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            sess, out = self._make_session(base)
            png = self._write_png(sess.cwd / "demo.png")

            # Command listed in GROUPS
            self.assertIn("attach", vela_commands.GROUPS["Conversation"])

            # Empty list
            sess.handle_line("/attach")
            self.assertIn("No images attached.", out[-1])

            # Attach relative path (quoted)
            sess.handle_line('/attach "demo.png"')
            self.assertIn("Attached image:", out[-1])
            self.assertIn("(1 pending)", out[-1])
            self.assertEqual(len(sess.pending_images), 1)
            self.assertEqual(sess.pending_images[0], {"path": str(png.resolve()), "mime": "image/png"})

            # Listing shows staged image
            out.clear()
            sess.handle_line("/attach")
            self.assertIn(str(png.resolve()), "\n".join(out))

            # Clear removes staged images
            sess.handle_line("/attach clear")
            self.assertIn("Cleared attached images.", out[-1])
            self.assertEqual(sess.pending_images, [])

            # Re-attach and fail turn -> pending_images preserved
            sess.handle_line(f"/attach {png}")
            self.assertEqual(len(sess.pending_images), 1)
            with mock.patch.object(providers, "stream_model_messages", side_effect=RuntimeError("boom")):
                sess._turn("describe")
            self.assertEqual(len(sess.pending_images), 1)
            self.assertEqual(sess.messages, [])

            # Succeed turn -> pending_images consumed
            captured: list[list[dict[str, Any]]] = []

            def fake_ok(model_spec, messages, env_path, **kwargs):
                captured.append(messages)
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": model_spec,
                    "reply": "ok",
                    "elapsed_ms": 10,
                    "tokens": 2,
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "cached_tokens": 0,
                    "usd": 0.0,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_ok):
                sess._turn("describe again")
            self.assertEqual(sess.pending_images, [])
            self.assertEqual(captured[0][0]["images"], [{"path": str(png.resolve()), "mime": "image/png"}])

            # /history and /export show [attached image: ...]
            out.clear()
            sess.handle_line("/history 5")
            self.assertIn(f"[attached image: {png.resolve()}]", "\n".join(out))
            md = vela_commands._format_export_markdown(sess.messages)
            self.assertIn(f"[attached image: {png.resolve()}]", md)

            # /new clears pending_images
            sess.handle_line(f"/attach {png}")
            self.assertEqual(len(sess.pending_images), 1)
            sess.handle_line("/new")
            self.assertEqual(sess.pending_images, [])
            sess.close()

            # Headless --image wiring
            hsess, _ = self._make_session(base)
            stdout = io.StringIO()
            stderr = io.StringIO()
            headless_msgs: list[list[dict[str, Any]]] = []

            def fake_headless(model_spec, messages, env_path, **kwargs):
                headless_msgs.append(messages)
                oa_encoded = providers._build_openai_messages(messages, "sys")
                self.assertEqual(
                    oa_encoded[-1]["content"][1]["image_url"]["url"],
                    f"data:image/png;base64,{ONE_PX_PNG_B64}",
                )
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": model_spec,
                    "reply": "headless ok",
                    "elapsed_ms": 15,
                    "tokens": 5,
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "cached_tokens": 0,
                    "usd": 0.0,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            with mock.patch.object(providers, "stream_model_messages", side_effect=fake_headless):
                rc = vela.run_headless(
                    hsess,
                    "check image",
                    output_format="json",
                    images=[str(png)],
                    stdout=stdout,
                    stderr=stderr,
                )
            self.assertEqual(rc, 0)
            summary = json.loads(stdout.getvalue())
            self.assertTrue(summary["ok"])
            self.assertEqual(
                summary["transcript"][0]["images"],
                [{"path": str(png.resolve()), "mime": "image/png"}],
            )
            self.assertNotIn(ONE_PX_PNG_B64, stdout.getvalue())

            # Headless invalid image returns exit code 1 with ok=False
            bad_sess, _ = self._make_session(base)
            bad_out = io.StringIO()
            bad_err = io.StringIO()
            rc_bad = vela.run_headless(
                bad_sess,
                "bad",
                output_format="json",
                images=[str(base / "missing.png")],
                stdout=bad_out,
                stderr=bad_err,
            )
            self.assertEqual(rc_bad, 1)
            bad_summary = json.loads(bad_out.getvalue())
            self.assertFalse(bad_summary["ok"])
            self.assertIn("not found", bad_summary["error"].lower())

            # main() validates --image via providers.validate_image_path (rejects .txt)
            bad_txt = base / "not_an_image.txt"
            bad_txt.write_text("hi", encoding="utf-8")
            with mock.patch.object(
                sys,
                "argv",
                ["vela", "-p", "hi", "--model", "openrouter:test/model", "--image", str(bad_txt)],
            ):
                with mock.patch("sys.stderr", new=io.StringIO()) as err_buf:
                    with self.assertRaises(SystemExit) as sysex:
                        vela.main()
            self.assertEqual(sysex.exception.code, 2)
            self.assertIn("image/png", err_buf.getvalue())

    def test_retry_preserves_attached_images_and_restores_pending_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            sess, _ = self._make_session(base)
            png = self._write_png(sess.cwd / "retry_pic.png")
            expected_img = [{"path": str(png.resolve()), "mime": "image/png"}]
            captured_msgs: list[list[dict[str, Any]]] = []

            def fake_ok(model_spec, messages, env_path, **kwargs):
                captured_msgs.append([dict(m) for m in messages])
                return {
                    "ok": True,
                    "provider": "openrouter",
                    "model": model_spec,
                    "reply": f"ok-{len(captured_msgs)}",
                    "elapsed_ms": 10,
                    "tokens": 5,
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "cached_tokens": 0,
                    "usd": 0.0,
                    "finish_reason": "stop",
                    "warning": "",
                    "transcript_messages": None,
                }

            try:
                sess.handle_line(f'/attach "{png}"')
                with mock.patch.object(providers, "stream_model_messages", side_effect=fake_ok):
                    sess._turn("describe pic")
                self.assertEqual(sess.pending_images, [])
                self.assertEqual(sess.messages[0].get("images"), expected_img)

                # Failed /retry restores previous turn AND leaves pending_images empty
                with mock.patch.object(providers, "stream_model_messages", side_effect=RuntimeError("net fail")):
                    sess.handle_line("/retry")
                self.assertEqual(sess.pending_images, [])
                self.assertEqual(sess.messages[0].get("images"), expected_img)

                # Successful /retry preserves the attached image and clears pending_images
                with mock.patch.object(providers, "stream_model_messages", side_effect=fake_ok):
                    sess.handle_line("/retry")
                self.assertEqual(sess.pending_images, [])
                self.assertEqual(len(captured_msgs), 2)
                self.assertEqual(captured_msgs[1][0].get("images"), expected_img)
                self.assertEqual(sess.messages[0].get("images"), expected_img)
            finally:
                sess.close()

    def test_interactive_cli_image_flag_seeds_pending_images(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            env_path = base / ".env"
            env_path.write_text("OPENROUTER_API_KEY=sk-test\n", encoding="utf-8")
            png = self._write_png(base / "cli_pic.png")
            seen_pending: list[dict[str, str]] = []

            class FakeTtyStdin:
                def isatty(self) -> bool:
                    return True

            def fake_run(self_sess: vela.VelaSession) -> None:
                seen_pending.extend(self_sess.pending_images)
                self_sess.close()

            with (
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "vela",
                        "--env",
                        str(env_path),
                        "--cwd",
                        str(base),
                        "--model",
                        "openrouter:test/model",
                        "--image",
                        str(png),
                    ],
                ),
                mock.patch.object(sys, "stdin", FakeTtyStdin()),
                mock.patch.object(providers, "get_all_provider_statuses", return_value=[]),
                mock.patch.object(vela.VelaSession, "run", fake_run),
            ):
                vela.main()

            self.assertEqual(seen_pending, [{"path": str(png.resolve()), "mime": "image/png"}])


if __name__ == "__main__":
    unittest.main()
