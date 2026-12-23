from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import providers


def _count_cache_control(obj: Any) -> int:
    """Recursively count every 'cache_control' key in a JSON-serializable payload."""
    if isinstance(obj, dict):
        count = 1 if "cache_control" in obj else 0
        for v in obj.values():
            count += _count_cache_control(v)
        return count
    if isinstance(obj, list):
        return sum(_count_cache_control(item) for item in obj)
    return 0


class TestProviderCaching(unittest.TestCase):
    def test_anthropic_cache_breakpoints_across_six_tool_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("ANTHROPIC_API_KEY=sk-ant-test\n", encoding="utf-8")
            captured_payloads: list[dict[str, Any]] = []
            round_counter = {"n": 0}

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                captured_payloads.append(payload)
                r = round_counter["n"]
                round_counter["n"] += 1
                yield {
                    "type": "message_start",
                    "message": {
                        "usage": {
                            "input_tokens": 100,
                            "cache_read_input_tokens": 1000 * r,
                            "cache_creation_input_tokens": 200 if r == 0 else 50,
                        }
                    },
                }
                if r < 6:
                    yield {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "tool_use", "id": f"tu_{r}", "name": "bash"},
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": f'{{"command": "echo round-{r}"}}'},
                    }
                    yield {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use"},
                        "usage": {"output_tokens": 25},
                    }
                else:
                    yield {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "All six rounds complete."},
                    }
                    yield {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 40},
                    }

            def fake_bash(name, raw_args, preset, cwd, on_event, transcript_path=None):
                return ({"command": "echo ok"}, "ok\n[exit_code: 0]", False)

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                res = providers._stream_sse_api(
                    "anthropic_api",
                    "claude-sonnet-4-20250514",
                    [{"role": "user", "content": "Run 6 commands"}],
                    env_path,
                    system_prompt="Static system prompt.",
                    cwd=Path(td),
                )

            self.assertEqual(res["reply"], "All six rounds complete.")
            self.assertEqual(len(captured_payloads), 7)
            self.assertEqual(res["tool_rounds"], 6)
            self.assertEqual(res["tool_calls"], 6)

            for idx, payload in enumerate(captured_payloads):
                sys_field = payload.get("system")
                self.assertIsInstance(sys_field, list, f"round {idx} system should be a list")
                self.assertEqual(len(sys_field), 1)
                self.assertEqual(sys_field[0]["type"], "text")
                self.assertEqual(sys_field[0]["text"], "Static system prompt.")
                self.assertEqual(sys_field[0]["cache_control"], {"type": "ephemeral"})

                tools_field = payload.get("tools")
                self.assertIsInstance(tools_field, list)
                self.assertEqual(tools_field[-1].get("cache_control"), {"type": "ephemeral"})

                msgs_field = payload.get("messages")
                self.assertIsInstance(msgs_field, list)
                last_content = msgs_field[-1]["content"]
                self.assertIsInstance(last_content, list)
                self.assertEqual(last_content[-1].get("cache_control"), {"type": "ephemeral"})

                total_markers = _count_cache_control(payload)
                self.assertLessEqual(total_markers, 3, f"round {idx} exceeded 3 cache_control markers: {total_markers}")
                self.assertEqual(total_markers, 3, f"round {idx} expected 3 cache_control markers")

    def test_anthropic_usage_normalizes_input_and_cached_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("ANTHROPIC_API_KEY=sk-ant-test\n", encoding="utf-8")
            events: list[dict[str, Any]] = []

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                yield {
                    "type": "message_start",
                    "message": {
                        "usage": {
                            "input_tokens": 200,
                            "cache_read_input_tokens": 5000,
                            "cache_creation_input_tokens": 300,
                        }
                    },
                }
                yield {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Hello cached world."},
                }
                yield {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 150},
                }

            with mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse):
                res = providers._stream_sse_api(
                    "anthropic_api",
                    "claude-sonnet-4-20250514",
                    [{"role": "user", "content": "hi"}],
                    env_path,
                    system_prompt="sys",
                    on_event=events.append,
                    cwd=Path(td),
                )

            self.assertEqual(res["input_tokens"], 5500)
            self.assertEqual(res["cached_tokens"], 5000)
            self.assertEqual(res["cache_write_tokens"], 300)
            self.assertEqual(res["output_tokens"], 150)
            self.assertEqual(res["tokens"], 5650)
            self.assertEqual(res["tool_rounds"], 0)
            self.assertEqual(res["tool_calls"], 0)

            usage_events = [e for e in events if e.get("type") == "usage"]
            self.assertTrue(usage_events)
            self.assertEqual(usage_events[-1]["cached_tokens"], 5000)
            self.assertEqual(usage_events[-1]["input_tokens"], 5500)
            self.assertEqual(usage_events[-1]["output_tokens"], 150)
            self.assertEqual(usage_events[-1]["total_tokens"], 5650)

    def test_anthropic_replays_thinking_blocks_and_honors_thinking_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("ANTHROPIC_API_KEY=sk-ant-test\nVELA_THINKING_BUDGET=4000\n", encoding="utf-8")
            captured_payloads: list[dict[str, Any]] = []
            events: list[dict[str, Any]] = []
            round_counter = {"n": 0}

            def fake_sse(url: str, *, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 600.0):
                captured_payloads.append(payload)
                r = round_counter["n"]
                round_counter["n"] += 1
                if r == 0:
                    yield {
                        "type": "message_start",
                        "message": {"usage": {"input_tokens": 100}},
                    }
                    yield {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "thinking", "thinking": ""},
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": "Let me inspect "},
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "thinking_delta", "thinking": "the directory."},
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "signature_delta", "signature": "sig_part_1_"},
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "signature_delta", "signature": "sig_part_2"},
                    }
                    yield {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {"type": "redacted_thinking", "data": "opaque_blob"},
                    }
                    yield {
                        "type": "content_block_start",
                        "index": 2,
                        "content_block": {"type": "tool_use", "id": "tu_think_1", "name": "bash"},
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": 2,
                        "delta": {"type": "input_json_delta", "partial_json": '{"command": "ls"}'},
                    }
                    yield {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use"},
                        "usage": {"output_tokens": 80},
                    }
                else:
                    yield {
                        "type": "message_start",
                        "message": {"usage": {"input_tokens": 200}},
                    }
                    yield {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Done thinking."},
                    }
                    yield {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 30},
                    }

            def fake_bash(name, raw_args, preset, cwd, on_event, transcript_path=None):
                return ({"command": "ls"}, "file.py\n[exit_code: 0]", False)

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                os.environ.pop("VELA_THINKING_BUDGET", None)
                res = providers._stream_sse_api(
                    "anthropic_api",
                    "claude-sonnet-4-20250514",
                    [{"role": "user", "content": "list files"}],
                    env_path,
                    system_prompt="sys",
                    on_event=events.append,
                    cwd=Path(td),
                )

            self.assertEqual(res["reply"], "Done thinking.")
            self.assertEqual(len(captured_payloads), 2)

            # Verify thinking budget & max_tokens > budget_tokens
            p0 = captured_payloads[0]
            self.assertEqual(p0.get("thinking"), {"type": "enabled", "budget_tokens": 4000})
            self.assertGreater(p0["max_tokens"], 4000)

            # Verify round 2 assistant message echoes thinking + redacted_thinking BEFORE tool_use
            p1 = captured_payloads[1]
            assistant_msgs = [m for m in p1["messages"] if m["role"] == "assistant"]
            self.assertEqual(len(assistant_msgs), 1)
            blocks = assistant_msgs[0]["content"]
            self.assertEqual(blocks[0], {
                "type": "thinking",
                "thinking": "Let me inspect the directory.",
                "signature": "sig_part_1_sig_part_2",
            })
            self.assertEqual(blocks[1], {
                "type": "redacted_thinking",
                "data": "opaque_blob",
            })
            self.assertEqual(blocks[2]["type"], "tool_use")
            self.assertEqual(blocks[2]["id"], "tu_think_1")

            # Verify thinking status event was emitted
            self.assertIn({"type": "status", "text": "thinking"}, events)

            # Also verify thinking is omitted by default when VELA_THINKING_BUDGET is unset
            env_path.write_text("ANTHROPIC_API_KEY=sk-ant-test\n", encoding="utf-8")
            default_payloads: list[dict[str, Any]] = []

            def fake_sse_default(url, *, headers, payload, timeout_s=600.0):
                default_payloads.append(payload)
                yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}
                yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}}

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_default),
            ):
                os.environ.pop("VELA_THINKING_BUDGET", None)
                providers._stream_sse_api(
                    "anthropic_api",
                    "claude-sonnet-4-20250514",
                    [{"role": "user", "content": "hi"}],
                    env_path,
                    cwd=Path(td),
                )
            self.assertNotIn("thinking", default_payloads[0])

    def test_openrouter_claude_gets_cache_control_but_non_claude_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("OPENROUTER_API_KEY=sk-or-test\n", encoding="utf-8")

            # 1) Claude on OpenRouter across 2 rounds (tool call + final)
            claude_payloads: list[dict[str, Any]] = []
            round_counter = {"n": 0}

            def fake_sse_claude(url, *, headers, payload, timeout_s=600.0):
                claude_payloads.append(payload)
                r = round_counter["n"]
                round_counter["n"] += 1
                if r == 0:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "bash", "arguments": '{"command": "pwd"}'},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                    yield {"usage": {"prompt_tokens": 500, "completion_tokens": 20, "total_tokens": 520}}
                else:
                    yield {"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}
                    yield {
                        "usage": {
                            "prompt_tokens": 600,
                            "completion_tokens": 10,
                            "total_tokens": 610,
                            "prompt_tokens_details": {"cached_tokens": 450},
                        }
                    }

            def fake_bash(name, raw_args, preset, cwd, on_event, transcript_path=None):
                return ({"command": "pwd"}, "/tmp\n[exit_code: 0]", False)

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_claude),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                res_claude = providers._stream_sse_api(
                    "openrouter",
                    "anthropic/claude-sonnet-4",
                    [{"role": "user", "content": "where am i?"}],
                    env_path,
                    system_prompt="System instructions.",
                    cwd=Path(td),
                )

            self.assertEqual(len(claude_payloads), 2)
            self.assertEqual(res_claude["cached_tokens"], 450)
            self.assertEqual(res_claude["tool_rounds"], 1)
            self.assertEqual(res_claude["tool_calls"], 1)

            for r_idx, payload in enumerate(claude_payloads):
                msgs = payload["messages"]
                self.assertEqual(msgs[0]["role"], "system")
                self.assertIsInstance(msgs[0]["content"], list)
                self.assertEqual(msgs[0]["content"][-1]["cache_control"], {"type": "ephemeral"})
                self.assertIsInstance(msgs[-1]["content"], list)
                self.assertEqual(msgs[-1]["content"][-1]["cache_control"], {"type": "ephemeral"})
                self.assertLessEqual(
                    _count_cache_control(payload),
                    2,
                    f"OpenRouter Claude round {r_idx} exceeded 2 cache_control markers",
                )

            # 2) Non-Claude on OpenRouter keeps plain string content with zero cache_control
            gpt_payloads: list[dict[str, Any]] = []

            def fake_sse_gpt(url, *, headers, payload, timeout_s=600.0):
                gpt_payloads.append(payload)
                yield {"choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}]}
                yield {"usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}

            with mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_gpt):
                providers._stream_sse_api(
                    "openrouter",
                    "openai/gpt-5",
                    [{"role": "user", "content": "hi"}],
                    env_path,
                    system_prompt="System instructions.",
                    cwd=Path(td),
                )

            self.assertEqual(len(gpt_payloads), 1)
            self.assertEqual(_count_cache_control(gpt_payloads[0]), 0)
            for msg in gpt_payloads[0]["messages"]:
                self.assertIsInstance(msg["content"], str)

    def test_openai_and_gemini_extract_cached_tokens_and_tool_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text(
                "OPENAI_API_KEY=sk-openai-test\nGEMINI_API_KEY=gem-test\n",
                encoding="utf-8",
            )

            def fake_bash(name, raw_args, preset, cwd, on_event, transcript_path=None):
                return ({"command": "echo hi"}, "hi\n[exit_code: 0]", False)

            # OpenAI: 1 tool round with 2 parallel tool calls, cached_tokens=800
            oa_round = {"n": 0}
            oa_events: list[dict[str, Any]] = []

            def fake_sse_openai(url, *, headers, payload, timeout_s=600.0):
                r = oa_round["n"]
                oa_round["n"] += 1
                if r == 0:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "call_a", "function": {"name": "bash", "arguments": '{"command": "echo 1"}'}},
                                    {"index": 1, "id": "call_b", "function": {"name": "bash", "arguments": '{"command": "echo 2"}'}},
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                    yield {
                        "usage": {
                            "prompt_tokens": 1000,
                            "completion_tokens": 40,
                            "total_tokens": 1040,
                            "prompt_tokens_details": {"cached_tokens": 300},
                        }
                    }
                else:
                    yield {"choices": [{"delta": {"content": "openai done"}, "finish_reason": "stop"}]}
                    yield {
                        "usage": {
                            "prompt_tokens": 1200,
                            "completion_tokens": 30,
                            "total_tokens": 1230,
                            "prompt_tokens_details": {"cached_tokens": 500},
                        }
                    }

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_openai),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                res_oa = providers._stream_sse_api(
                    "openai_api",
                    "gpt-4o",
                    [{"role": "user", "content": "run two commands"}],
                    env_path,
                    on_event=oa_events.append,
                    cwd=Path(td),
                )

            self.assertEqual(res_oa["cached_tokens"], 800)
            self.assertEqual(res_oa["tool_rounds"], 1)
            self.assertEqual(res_oa["tool_calls"], 2)
            oa_usage_events = [e for e in oa_events if e.get("type") == "usage"]
            self.assertEqual(oa_usage_events[-1]["cached_tokens"], 800)

            # Gemini: 1 tool round with 1 tool call, cachedContentTokenCount=900
            gem_round = {"n": 0}
            gem_events: list[dict[str, Any]] = []

            def fake_sse_gemini(url, *, headers, payload, timeout_s=600.0):
                r = gem_round["n"]
                gem_round["n"] += 1
                if r == 0:
                    yield {
                        "candidates": [{
                            "content": {"parts": [{"functionCall": {"name": "bash", "args": {"command": "echo g"}}}]},
                            "finishReason": "STOP",
                        }],
                        "usageMetadata": {
                            "promptTokenCount": 1000,
                            "candidatesTokenCount": 20,
                            "totalTokenCount": 1020,
                            "cachedContentTokenCount": 400,
                        },
                    }
                else:
                    yield {
                        "candidates": [{
                            "content": {"parts": [{"text": "gemini done"}]},
                            "finishReason": "STOP",
                        }],
                        "usageMetadata": {
                            "promptTokenCount": 1100,
                            "candidatesTokenCount": 25,
                            "totalTokenCount": 1125,
                            "cachedContentTokenCount": 500,
                        },
                    }

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_gemini),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                res_gem = providers._stream_sse_api(
                    "gemini_api",
                    "gemini-2.5-pro",
                    [{"role": "user", "content": "run one command"}],
                    env_path,
                    on_event=gem_events.append,
                    cwd=Path(td),
                )

            self.assertEqual(res_gem["cached_tokens"], 900)
            self.assertEqual(res_gem["tool_rounds"], 1)
            self.assertEqual(res_gem["tool_calls"], 1)
            gem_usage_events = [e for e in gem_events if e.get("type") == "usage"]
            self.assertEqual(gem_usage_events[-1]["cached_tokens"], 900)

    def test_codex_extracts_cached_tokens_and_command_execution_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sess = providers.CodexAppServerSession(cwd=Path(td))
            events: list[dict[str, Any]] = []

            for notif in [
                {"method": "turn/started", "params": {}},
                {"method": "item/started", "params": {"item": {"type": "commandExecution", "command": "ls"}}},
                {"method": "item/started", "params": {"item": {"type": "reasoning"}}},
                {"method": "item/started", "params": {"item": {"type": "commandExecution", "command": "pwd"}}},
                {"method": "item/agentMessage/delta", "params": {"delta": "codex reply"}},
                {
                    "method": "thread/tokenUsage/updated",
                    "params": {
                        "tokenUsage": {
                            "total": {
                                "inputTokens": 2000,
                                "outputTokens": 100,
                                "totalTokens": 2100,
                                "cachedInputTokens": 1500,
                            }
                        }
                    },
                },
                {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
            ]:
                sess._notifs.put(notif)

            with (
                mock.patch.object(sess, "_ensure_thread", return_value="thr_1"),
                mock.patch.object(sess, "_request", return_value={"turn": {"id": "turn_1"}}),
            ):
                res = sess.run_turn("gpt-5-codex", "hi", on_event=events.append)

            self.assertEqual(res["reply"], "codex reply")
            self.assertEqual(res["cached_tokens"], 1500)
            self.assertIsNone(res["cache_write_tokens"])
            self.assertEqual(res["tool_calls"], 2)
            self.assertEqual(res["tool_rounds"], 2)
            usage_events = [e for e in events if e.get("type") == "usage"]
            self.assertTrue(usage_events)
            self.assertEqual(usage_events[-1]["cached_tokens"], 1500)

    def test_stream_model_messages_propagates_cache_and_tool_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("ANTHROPIC_API_KEY=sk-ant-test\n", encoding="utf-8")

            def fake_sse(url, *, headers, payload, timeout_s=600.0):
                yield {
                    "type": "message_start",
                    "message": {
                        "usage": {
                            "input_tokens": 50,
                            "cache_read_input_tokens": 1200,
                            "cache_creation_input_tokens": 80,
                        }
                    },
                }
                yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}
                yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 20}}

            with mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse):
                res = providers.stream_model_messages(
                    "anthropic_api:claude-sonnet-4-20250514",
                    [{"role": "user", "content": "hi"}],
                    env_path,
                    system_prompt="sys",
                    cwd=Path(td),
                )

            self.assertEqual(res["input_tokens"], 1330)
            self.assertEqual(res["cached_tokens"], 1200)
            self.assertEqual(res["cache_write_tokens"], 80)
            self.assertEqual(res["tool_rounds"], 0)
            self.assertEqual(res["tool_calls"], 0)

    def test_cache_helpers_edge_cases_and_google_oauth_telemetry(self) -> None:
        # Empty system_parts returns [] and strips stale cache_control without mutating inputs
        orig_tools = [
            {"name": "t1", "cache_control": {"type": "ephemeral"}},
            {"name": "t2", "cache_control": {"type": "ephemeral"}},
        ]
        orig_msgs = [
            {"role": "user", "content": [{"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]
        sys_blocks, tools_out, msgs_out = providers._apply_anthropic_cache_breakpoints([], orig_tools, orig_msgs)
        self.assertEqual(sys_blocks, [])
        self.assertNotIn("cache_control", tools_out[0])
        self.assertEqual(tools_out[1]["cache_control"], {"type": "ephemeral"})
        self.assertNotIn("cache_control", msgs_out[0]["content"][0])
        self.assertEqual(msgs_out[2]["content"], [{"type": "text", "text": "c", "cache_control": {"type": "ephemeral"}}])
        self.assertEqual(_count_cache_control({"system": sys_blocks, "tools": tools_out, "messages": msgs_out}), 2)
        # Originals untouched
        self.assertIn("cache_control", orig_tools[0])
        self.assertEqual(orig_msgs[2]["content"], "c")

        # OpenRouter helper strips stale markers and skips non-anthropic slugs
        or_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "u1", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ]
        untouched = providers._apply_openrouter_claude_cache(or_msgs, "openai/gpt-5")
        self.assertIs(untouched, or_msgs)
        tagged = providers._apply_openrouter_claude_cache(or_msgs, "Anthropic/claude-3.7-sonnet")
        self.assertEqual(_count_cache_control(tagged), 2)
        self.assertNotIn("cache_control", tagged[1]["content"][0])
        self.assertEqual(tagged[0]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(tagged[-1]["content"][0]["cache_control"], {"type": "ephemeral"})

        # _stream_google_oauth returns cached_tokens, cache_write_tokens, tool_rounds, tool_calls
        with tempfile.TemporaryDirectory() as td:
            fake_proc = mock.MagicMock()
            lines = iter([
                '{"event": "result", "result": {"response": "hi", "usage": {"input_tokens": 300, "output_tokens": 50, "cached_tokens": 120}}}\n',
                "",
            ])
            fake_proc.stdout.readline.side_effect = lambda: next(lines)
            fake_proc.stderr.readline.return_value = ""
            fake_proc.wait.return_value = 0
            with (
                mock.patch.object(providers, "find_agy_bin", return_value="agy"),
                mock.patch.object(providers.subprocess, "Popen", return_value=fake_proc),
            ):
                res = providers._stream_google_oauth("gemini-test", "hi", cwd=Path(td))
            self.assertEqual(res["reply"], "hi")
            self.assertEqual(res["cached_tokens"], 120)
            self.assertIsNone(res["cache_write_tokens"])
            self.assertEqual(res["tool_rounds"], 0)
            self.assertEqual(res["tool_calls"], 0)


if __name__ == "__main__":
    unittest.main()
