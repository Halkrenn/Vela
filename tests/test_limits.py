from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import providers


def _fake_bash(name, raw_args, preset, cwd, on_event, transcript_path=None):
    return ({"command": "echo ok"}, "ok\n[exit_code: 0]", False)


class TestLimits(unittest.TestCase):
    def test_constants_and_resolvers(self) -> None:
        self.assertEqual(providers.DEFAULT_MAX_TOOL_ROUNDS, 0)
        self.assertEqual(providers.MAX_TOOL_ROUNDS, 0)
        self.assertEqual(providers.DEFAULT_ANTHROPIC_MAX_TOKENS, 16384)

        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("VELA_MAX_ROUNDS", None)
                os.environ.pop("VELA_MAX_TOKENS", None)

                # Defaults when unset
                self.assertEqual(providers._resolve_max_rounds(None, env_path), 0)
                self.assertEqual(providers._resolve_max_tokens("anthropic_api", env_path), 16384)
                self.assertIsNone(providers._resolve_max_tokens("openrouter", env_path))
                self.assertIsNone(providers._resolve_max_tokens("openai_api", env_path))
                self.assertIsNone(providers._resolve_max_tokens("gemini_api", env_path))

                # Explicit overrides env and clamps negatives to 0
                env_path.write_text("VELA_MAX_ROUNDS=5\nVELA_MAX_TOKENS=32768\n", encoding="utf-8")
                self.assertEqual(providers._resolve_max_rounds(None, env_path), 5)
                self.assertEqual(providers._resolve_max_rounds(0, env_path), 0)
                self.assertEqual(providers._resolve_max_rounds(-3, env_path), 0)
                self.assertEqual(providers._resolve_max_rounds(12, env_path), 12)
                for p in ("anthropic_api", "openrouter", "openai_api", "gemini_api"):
                    self.assertEqual(providers._resolve_max_tokens(p, env_path), 32768)

                # Invalid values fall back to defaults
                env_path.write_text("VELA_MAX_ROUNDS=abc\nVELA_MAX_TOKENS=0\n", encoding="utf-8")
                self.assertEqual(providers._resolve_max_rounds(None, env_path), 0)
                self.assertEqual(providers._resolve_max_tokens("anthropic_api", env_path), 16384)
                self.assertIsNone(providers._resolve_max_tokens("openai_api", env_path))

                env_path.write_text("VELA_MAX_ROUNDS=-4\nVELA_MAX_TOKENS=-100\n", encoding="utf-8")
                self.assertEqual(providers._resolve_max_rounds(None, env_path), 0)
                self.assertEqual(providers._resolve_max_tokens("anthropic_api", env_path), 16384)
                self.assertIsNone(providers._resolve_max_tokens("gemini_api", env_path))

                # Process env fallback when .env absent
                env_path.unlink()
                os.environ["VELA_MAX_ROUNDS"] = "7"
                os.environ["VELA_MAX_TOKENS"] = "8192"
                self.assertEqual(providers._resolve_max_rounds(None, env_path), 7)
                self.assertEqual(providers._resolve_max_tokens("openrouter", env_path), 8192)

    def test_unlimited_rounds_exceeds_64(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
            round_counter = {"n": 0}

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                r = round_counter["n"]
                round_counter["n"] += 1
                if r < 70:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": f"call_{r}",
                                    "function": {"name": "bash", "arguments": f'{{"command": "echo {r}"}}'},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                else:
                    yield {"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse),
                mock.patch.object(providers, "_execute_bash_call", side_effect=_fake_bash),
            ):
                os.environ.pop("VELA_MAX_ROUNDS", None)
                res = providers._stream_sse_api(
                    "openai_api",
                    "gpt-4o",
                    [{"role": "user", "content": "run 70 rounds"}],
                    env_path,
                    cwd=Path(td),
                )

            self.assertEqual(round_counter["n"], 71)
            self.assertEqual(res["tool_rounds"], 70)
            self.assertEqual(res["tool_calls"], 70)
            self.assertEqual(res["warning"], "")
            self.assertEqual(res["reply"], "done")
            self.assertEqual(res["finish_reason"], "stop")

    def test_explicit_max_rounds_stops_with_finish_reason_max_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text(
                "OPENAI_API_KEY=sk-oa\nOPENROUTER_API_KEY=sk-or\nGEMINI_API_KEY=gem\nANTHROPIC_API_KEY=sk-ant\n",
                encoding="utf-8",
            )

            cases = [
                ("openai_api", "gpt-4o"),
                ("openrouter", "openai/gpt-4o"),
                ("gemini_api", "gemini-2.5-pro"),
                ("anthropic_api", "claude-sonnet-4-20250514"),
            ]

            for provider, slug in cases:
                calls = {"n": 0}

                def make_fake_sse(prov: str, counter: dict[str, int]):
                    def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                        r = counter["n"]
                        counter["n"] += 1
                        if prov in ("openai_api", "openrouter"):
                            yield {
                                "choices": [{
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": f"call_{r}",
                                            "function": {"name": "bash", "arguments": '{"command": "echo loop"}'},
                                        }]
                                    },
                                    "finish_reason": "tool_calls",
                                }]
                            }
                        elif prov == "gemini_api":
                            yield {
                                "candidates": [{
                                    "content": {"parts": [{"functionCall": {"name": "bash", "args": {"command": "echo loop"}}}]},
                                    "finishReason": "STOP",
                                }]
                            }
                        else:
                            yield {
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {"type": "tool_use", "id": f"tu_{r}", "name": "bash"},
                            }
                            yield {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "input_json_delta", "partial_json": '{"command": "echo loop"}'},
                            }
                            yield {
                                "type": "message_delta",
                                "delta": {"stop_reason": "tool_use"},
                                "usage": {"output_tokens": 10},
                            }
                    return fake_sse

                with (
                    mock.patch.dict(os.environ, {}, clear=False),
                    mock.patch.object(providers, "_iter_sse_json", side_effect=make_fake_sse(provider, calls)),
                    mock.patch.object(providers, "_execute_bash_call", side_effect=_fake_bash),
                ):
                    os.environ.pop("VELA_MAX_ROUNDS", None)
                    res = providers.stream_model_messages(
                        f"{provider}:{slug}",
                        [{"role": "user", "content": "loop forever"}],
                        env_path,
                        cwd=Path(td),
                        max_rounds=3,
                    )

                self.assertEqual(calls["n"], 3, f"{provider} should invoke API 3 times")
                self.assertEqual(res["tool_rounds"], 3, f"{provider} tool_rounds")
                self.assertEqual(res["tool_calls"], 3, f"{provider} tool_calls")
                self.assertEqual(res["finish_reason"], "max_rounds", f"{provider} finish_reason")
                self.assertIn("3", res["warning"], f"{provider} warning should mention 3")

            # Also verify VELA_MAX_ROUNDS=2 in .env caps rounds at 2
            env_path.write_text("OPENAI_API_KEY=sk-oa\nVELA_MAX_ROUNDS=2\n", encoding="utf-8")
            env_calls = {"n": 0}

            def fake_sse_env(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                r = env_calls["n"]
                env_calls["n"] += 1
                yield {
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": f"call_{r}",
                                "function": {"name": "bash", "arguments": '{"command": "echo loop"}'},
                            }]
                        },
                        "finish_reason": "tool_calls",
                    }]
                }

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_env),
                mock.patch.object(providers, "_execute_bash_call", side_effect=_fake_bash),
            ):
                os.environ.pop("VELA_MAX_ROUNDS", None)
                res_env = providers._stream_sse_api(
                    "openai_api",
                    "gpt-4o",
                    [{"role": "user", "content": "loop"}],
                    env_path,
                    cwd=Path(td),
                )

            self.assertEqual(env_calls["n"], 2)
            self.assertEqual(res_env["tool_rounds"], 2)
            self.assertEqual(res_env["finish_reason"], "max_rounds")
            self.assertIn("2", res_env["warning"])

    def test_anthropic_default_max_tokens_is_16384_and_env_overridable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"

            def capture_payload(provider: str, slug: str, env_text: str) -> dict[str, Any]:
                env_path.write_text(env_text, encoding="utf-8")
                captured: list[dict[str, Any]] = []

                def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                    captured.append(payload)
                    if provider in ("openai_api", "openrouter"):
                        yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
                    elif provider == "gemini_api":
                        yield {"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]}
                    else:
                        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}
                        yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}}

                with (
                    mock.patch.dict(os.environ, {}, clear=False),
                    mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse),
                ):
                    os.environ.pop("VELA_MAX_TOKENS", None)
                    os.environ.pop("VELA_THINKING_BUDGET", None)
                    providers._stream_sse_api(
                        provider,
                        slug,
                        [{"role": "user", "content": "hi"}],
                        env_path,
                        cwd=Path(td),
                    )
                self.assertEqual(len(captured), 1)
                return captured[0]

            # Defaults without VELA_MAX_TOKENS
            ant_default = capture_payload("anthropic_api", "claude-sonnet-4-20250514", "ANTHROPIC_API_KEY=sk-ant\n")
            self.assertEqual(ant_default["max_tokens"], 16384)

            oa_default = capture_payload("openai_api", "gpt-4o", "OPENAI_API_KEY=sk-oa\n")
            self.assertNotIn("max_tokens", oa_default)

            or_default = capture_payload("openrouter", "openai/gpt-4o", "OPENROUTER_API_KEY=sk-or\n")
            self.assertNotIn("max_tokens", or_default)

            gem_default = capture_payload("gemini_api", "gemini-2.5-pro", "GEMINI_API_KEY=gem\n")
            self.assertNotIn("generationConfig", gem_default)

            # With VELA_MAX_TOKENS=32768
            ant_env = capture_payload(
                "anthropic_api", "claude-sonnet-4-20250514", "ANTHROPIC_API_KEY=sk-ant\nVELA_MAX_TOKENS=32768\n"
            )
            self.assertEqual(ant_env["max_tokens"], 32768)

            oa_env = capture_payload("openai_api", "gpt-4o", "OPENAI_API_KEY=sk-oa\nVELA_MAX_TOKENS=32768\n")
            self.assertEqual(oa_env["max_tokens"], 32768)

            or_env = capture_payload("openrouter", "openai/gpt-4o", "OPENROUTER_API_KEY=sk-or\nVELA_MAX_TOKENS=32768\n")
            self.assertEqual(or_env["max_tokens"], 32768)

            gem_env = capture_payload("gemini_api", "gemini-2.5-pro", "GEMINI_API_KEY=gem\nVELA_MAX_TOKENS=32768\n")
            self.assertEqual(gem_env.get("generationConfig"), {"maxOutputTokens": 32768})

            # Anthropic thinking budget keeps max(max_tokens, thinking_budget + 1024)
            ant_think = capture_payload(
                "anthropic_api",
                "claude-sonnet-4-20250514",
                "ANTHROPIC_API_KEY=sk-ant\nVELA_THINKING_BUDGET=20000\n",
            )
            self.assertEqual(ant_think["max_tokens"], 21024)

            ant_think_small = capture_payload(
                "anthropic_api",
                "claude-sonnet-4-20250514",
                "ANTHROPIC_API_KEY=sk-ant\nVELA_THINKING_BUDGET=4000\n",
            )
            self.assertEqual(ant_think_small["max_tokens"], 16384)


if __name__ == "__main__":
    unittest.main()
