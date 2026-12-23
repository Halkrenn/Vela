from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import providers
import vela


def _py_bash_cmd(code: str) -> str:
    """Build a cross-platform shell command that runs a Python one-liner via sys.executable."""
    py_exe = sys.executable.replace("\\", "/")
    prefix = "& " if providers._is_windows() and providers.find_bash_bin() is None else ""
    escaped = code.replace('"', '\\"')
    return f'{prefix}"{py_exe}" -c "{escaped}"'


class TestCanonicalTranscript(unittest.TestCase):
    def _make_session(
        self,
        tmp: Path,
        model: str = "openrouter:test/model",
        env_text: str = "OPENROUTER_API_KEY=sk-test\n",
    ) -> tuple[vela.VelaSession, list[str]]:
        out: list[str] = []
        env_path = tmp / ".env"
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

    def test_transcript_contains_intra_turn_tool_calls_and_results(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            cwd = base / "ws"
            cwd.mkdir()
            env_path = base / ".env"
            env_path.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
            transcript_path = base / "runtime" / "transcript.json"

            # Pre-warm bash probe cache
            providers.find_bash_bin()

            r1_cmd = _py_bash_cmd("print('round1-marker-output')")
            inspect_code = (
                "import json, os; "
                "data = json.load(open(os.environ['VELA_TRANSCRIPT'], encoding='utf-8')); "
                "print(json.dumps({"
                "'roles': [m.get('role') for m in data], "
                "'has_tc': bool(data[1].get('tool_calls')) if len(data) > 1 else False, "
                "'tool_out': data[2].get('content', '') if len(data) > 2 else ''"
                "}))"
            )
            r2_cmd = _py_bash_cmd(inspect_code)

            round_counter = {"n": 0}
            captured_payloads: list[dict[str, Any]] = []

            def fake_sse(
                url: str,
                *,
                headers: dict[str, str],
                payload: dict[str, Any],
                timeout_s: float = 600.0,
            ):
                captured_payloads.append(payload)
                r = round_counter["n"]
                round_counter["n"] += 1
                if r == 0:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_r1",
                                    "function": {"name": "bash", "arguments": json.dumps({"command": r1_cmd})},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                elif r == 1:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_r2",
                                    "function": {"name": "bash", "arguments": json.dumps({"command": r2_cmd})},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                else:
                    yield {"choices": [{"delta": {"content": "All inspected."}, "finish_reason": "stop"}]}

            initial_msgs = [{"role": "user", "content": "run two commands"}]
            providers._atomic_write_text(transcript_path, json.dumps(initial_msgs))

            with mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse):
                res = providers._stream_sse_api(
                    "openai_api",
                    "gpt-4o",
                    initial_msgs,
                    env_path,
                    system_prompt="Static sys.",
                    cwd=cwd,
                    transcript_path=transcript_path,
                )

            self.assertEqual(res["reply"], "All inspected.")
            self.assertEqual(res["tool_rounds"], 2)
            self.assertEqual(len(captured_payloads), 3)

            # Inspect what round 2's bash call saw in $VELA_TRANSCRIPT
            r3_msgs = captured_payloads[2]["messages"]
            r2_tool_msg = [m for m in r3_msgs if m.get("role") == "tool" and m.get("tool_call_id") == "call_r2"][0]
            first_line = r2_tool_msg["content"].splitlines()[0].strip()
            seen = json.loads(first_line)
            self.assertEqual(seen["roles"], ["user", "assistant", "tool"])
            self.assertTrue(seen["has_tc"])
            self.assertIn("round1-marker-output", seen["tool_out"])

            # Final returned transcript_messages preserves full intra-turn tool history
            t_msgs = res["transcript_messages"]
            self.assertIsInstance(t_msgs, list)
            self.assertEqual([m["role"] for m in t_msgs], ["user", "assistant", "tool", "assistant", "tool"])
            self.assertEqual(t_msgs[1]["tool_calls"][0]["id"], "call_r1")
            self.assertEqual(t_msgs[2]["tool_call_id"], "call_r1")
            self.assertIn("round1-marker-output", t_msgs[2]["content"])

    def test_mid_turn_pruning_shrinks_next_round_payload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            cwd = base / "ws"
            cwd.mkdir()
            env_path = base / ".env"
            env_path.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
            transcript_path = base / "runtime" / "transcript.json"

            providers.find_bash_bin()

            bloat_marker = "BLOAT_MARKER_" + ("Z" * 20_000)
            r1_cmd = _py_bash_cmd("print('BLOAT_MARKER_' + 'Z' * 20000)")
            prune_script = cwd / "prune_helper.py"
            prune_script.write_text(
                "import json, os\n"
                "p = os.environ['VELA_TRANSCRIPT']\n"
                "data = json.load(open(p, encoding='utf-8'))\n"
                "for m in data:\n"
                "    if m.get('role') == 'tool' and 'BLOAT_MARKER_' in m.get('content', ''):\n"
                "        m['content'] = '[pruned]'\n"
                "with open(p, 'w', encoding='utf-8') as f:\n"
                "    json.dump(data, f)\n"
                "print('pruned-ok')\n",
                encoding="utf-8",
            )
            py_exe = sys.executable.replace("\\", "/")
            prefix = "& " if providers._is_windows() and providers.find_bash_bin() is None else ""
            r2_cmd = f'{prefix}"{py_exe}" "{prune_script.as_posix()}"'

            round_counter = {"n": 0}
            captured_payloads: list[dict[str, Any]] = []

            def fake_sse(
                url: str,
                *,
                headers: dict[str, str],
                payload: dict[str, Any],
                timeout_s: float = 600.0,
            ):
                captured_payloads.append(payload)
                r = round_counter["n"]
                round_counter["n"] += 1
                if r == 0:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_bloat",
                                    "function": {"name": "bash", "arguments": json.dumps({"command": r1_cmd})},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                elif r == 1:
                    yield {
                        "choices": [{
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_prune",
                                    "function": {"name": "bash", "arguments": json.dumps({"command": r2_cmd})},
                                }]
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                else:
                    yield {"choices": [{"delta": {"content": "Pruned successfully."}, "finish_reason": "stop"}]}

            initial_msgs = [{"role": "user", "content": "dump then prune"}]
            providers._atomic_write_text(transcript_path, json.dumps(initial_msgs))

            with mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse):
                res = providers._stream_sse_api(
                    "openai_api",
                    "gpt-4o",
                    initial_msgs,
                    env_path,
                    system_prompt="Static sys.",
                    cwd=cwd,
                    transcript_path=transcript_path,
                )

            self.assertEqual(res["reply"], "Pruned successfully.")
            self.assertEqual(len(captured_payloads), 3)

            # Round 2 payload had the 20,000-char bloat
            r2_serialized = json.dumps(captured_payloads[1])
            self.assertIn(bloat_marker, r2_serialized)

            # Round 3 payload has "[pruned]" and NO 20,000-char bloat, while keeping round 2's tool trace!
            r3_serialized = json.dumps(captured_payloads[2])
            self.assertIn("[pruned]", r3_serialized)
            self.assertNotIn(bloat_marker, r3_serialized)
            self.assertNotIn("Z" * 100, r3_serialized)
            self.assertIn("pruned-ok", r3_serialized)
            self.assertLess(len(r3_serialized), len(r2_serialized) - 15_000)
            r3_bloat_tool = [m for m in captured_payloads[2]["messages"] if m.get("role") == "tool" and m.get("tool_call_id") == "call_bloat"][0]
            self.assertEqual(r3_bloat_tool["content"], "[pruned]")

            # Transcript file on disk and returned transcript_messages both reflect the pruned history
            on_disk = json.loads(transcript_path.read_text(encoding="utf-8"))
            self.assertEqual(on_disk[2]["content"], "[pruned]")
            self.assertEqual(res["transcript_messages"][2]["content"], "[pruned]")

    def test_mid_turn_pruning_on_anthropic_and_gemini_and_invalid_edit_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            cwd = base / "ws"
            cwd.mkdir()
            env_path = base / ".env"
            env_path.write_text(
                "ANTHROPIC_API_KEY=sk-ant\nGEMINI_API_KEY=gem-key\nVELA_THINKING_BUDGET=2048\n",
                encoding="utf-8",
            )

            # 1) Anthropic: mid-turn pruning preserves thinking block and shrinks round 3 payload
            ant_transcript = base / "runtime" / "ant_transcript.json"
            ant_payloads: list[dict[str, Any]] = []
            ant_round = {"n": 0}

            def fake_ant_sse(url, *, headers, payload, timeout_s=600.0):
                ant_payloads.append(payload)
                r = ant_round["n"]
                ant_round["n"] += 1
                if r == 0:
                    yield {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}
                    yield {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "plan"}}
                    yield {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_a"}}
                    yield {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "tu_1", "name": "bash"}}
                    yield {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"command": "dump"}'}}
                    yield {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 10}}
                elif r == 1:
                    yield {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "tu_2", "name": "bash"}}
                    yield {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"command": "prune"}'}}
                    yield {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 10}}
                else:
                    yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ant ok"}}
                    yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 10}}

            def fake_ant_bash(name, raw_args, preset, cwd_arg, on_event, transcript_path=None):
                parsed = json.loads(raw_args)
                if parsed["command"] == "dump":
                    return (parsed, "ANT_BLOAT_" + "B" * 5000, False)
                # Prune round 1 output in transcript_path
                assert transcript_path is not None
                data = json.loads(transcript_path.read_text(encoding="utf-8"))
                for m in data:
                    if m.get("role") == "tool" and "ANT_BLOAT_" in m.get("content", ""):
                        m["content"] = "[ant-pruned]"
                transcript_path.write_text(json.dumps(data), encoding="utf-8")
                return (parsed, "done\n[exit_code: 0]", False)

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_ant_sse),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_ant_bash),
            ):
                res_ant = providers._stream_sse_api(
                    "anthropic_api",
                    "claude-sonnet-4-20250514",
                    [{"role": "user", "content": "test anthropic"}],
                    env_path,
                    system_prompt="sys",
                    cwd=cwd,
                    transcript_path=ant_transcript,
                )

            self.assertEqual(res_ant["reply"], "ant ok")
            r3_ant = json.dumps(ant_payloads[2])
            self.assertIn("[ant-pruned]", r3_ant)
            self.assertNotIn("ANT_BLOAT_", r3_ant)
            self.assertIn("sig_a", r3_ant)

            # 2) Gemini: thoughtSignature preserved & invalid transcript edit ignored
            gem_transcript = base / "runtime" / "gem_transcript.json"
            gem_payloads: list[dict[str, Any]] = []
            gem_round = {"n": 0}

            def fake_gem_sse(url, *, headers, payload, timeout_s=600.0):
                gem_payloads.append(payload)
                r = gem_round["n"]
                gem_round["n"] += 1
                if r == 0:
                    yield {
                        "candidates": [{
                            "content": {
                                "parts": [{
                                    "functionCall": {"name": "bash", "args": {"command": "step1"}},
                                    "thoughtSignature": "gem_thought_sig_xyz",
                                }]
                            },
                            "finishReason": "STOP",
                        }]
                    }
                elif r == 1:
                    yield {
                        "candidates": [{
                            "content": {
                                "parts": [{"functionCall": {"name": "bash", "args": {"command": "corrupt"}}}]
                            },
                            "finishReason": "STOP",
                        }]
                    }
                else:
                    yield {
                        "candidates": [{
                            "content": {"parts": [{"text": "gem ok"}]},
                            "finishReason": "STOP",
                        }]
                    }

            def fake_gem_bash(name, raw_args, preset, cwd_arg, on_event, transcript_path=None):
                if preset["command"] == "step1":
                    return (preset, "step1-out\n[exit_code: 0]", False)
                assert transcript_path is not None
                # Write invalid JSON to transcript; Vela must ignore it and preserve history!
                transcript_path.write_text("{corrupted json", encoding="utf-8")
                return (preset, "corrupted\n[exit_code: 0]", False)

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_gem_sse),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_gem_bash),
            ):
                res_gem = providers._stream_sse_api(
                    "gemini_api",
                    "gemini-2.5-pro",
                    [{"role": "user", "content": "test gemini"}],
                    env_path,
                    system_prompt="sys",
                    cwd=cwd,
                    transcript_path=gem_transcript,
                )

            self.assertEqual(res_gem["reply"], "gem ok")
            r3_gem = json.dumps(gem_payloads[2])
            self.assertIn("gem_thought_sig_xyz", r3_gem)
            self.assertIn("step1-out", r3_gem)
            # Transcript file on disk was restored to valid JSON after invalid edit
            restored = providers.load_valid_transcript(gem_transcript)
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(len(restored), 5)

    def test_orphaned_tool_entries_sanitized_across_all_providers(self) -> None:
        corrupted: list[dict[str, Any]] = [
            # 1) Orphaned tool at very beginning (no preceding assistant tool_calls)
            {"role": "tool", "tool_call_id": "orphan_start", "name": "bash", "content": "stray"},
            {"role": "user", "content": "start task"},
            # 2) Assistant with 2 tool calls, only 1 answered + 1 duplicate + 1 unknown orphan
            {
                "role": "assistant",
                "content": "running commands",
                "tool_calls": [
                    {"id": "tc_keep", "name": "bash", "arguments": {"command": "echo keep"}},
                    {"id": "tc_missing", "name": "bash", "arguments": {"command": "echo drop"}},
                ],
                "thinking": [{"type": "thinking", "thinking": "thought text", "signature": "sig_1"}],
                "gemini_parts": [
                    {"text": "running commands"},
                    {"functionCall": {"id": "tc_keep", "name": "bash", "args": {"command": "echo keep"}}, "thoughtSignature": "gem_sig_keep"},
                    {"functionCall": {"id": "tc_missing", "name": "bash", "args": {"command": "echo drop"}}, "thoughtSignature": "gem_sig_drop"},
                ],
            },
            {"role": "tool", "tool_call_id": "tc_keep", "name": "bash", "content": "keep\n[exit_code: 0]"},
            {"role": "tool", "tool_call_id": "tc_keep", "name": "bash", "content": "duplicate answer"},
            {"role": "tool", "tool_call_id": "orphan_mid", "name": "bash", "content": "stray mid"},
            # 3) Assistant with tool_calls whose results were ALL deleted (empty content -> omitted)
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "tc_all_gone", "name": "bash", "arguments": {"command": "ls"}}],
            },
            # 4) Assistant with tool_calls whose results were ALL deleted (non-empty text -> stripped to text)
            {
                "role": "assistant",
                "content": "I tried to check.",
                "tool_calls": [{"id": "tc_gone_with_text", "name": "bash", "arguments": {"command": "pwd"}}],
            },
            # 5) Stray orphan tool after non-tool assistant
            {"role": "tool", "tool_call_id": "tc_gone_with_text", "name": "bash", "content": "late orphan"},
            {"role": "user", "content": "continue"},
        ]

        # Wait: item 4 IS immediately followed by item 5 with matching id "tc_gone_with_text"!
        # Put an unrelated user/text separator so item 4 is truly unmatched and item 5 is truly orphaned!
        corrupted.insert(8, {"role": "user", "content": "interrupting user"})

        sanitized = providers._sanitize_canonical_messages(corrupted)
        # Verify sanitized invariants
        seen_tc_ids: set[str] = set()
        seen_tool_ids: set[str] = set()
        for idx, msg in enumerate(sanitized):
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                tc_ids = [tc["id"] for tc in msg["tool_calls"]]
                seen_tc_ids.update(tc_ids)
                # Next N messages must match these exact tool_call_ids
                following = sanitized[idx + 1 : idx + 1 + len(tc_ids)]
                self.assertEqual([m["role"] for m in following], ["tool"] * len(tc_ids))
                self.assertEqual([m["tool_call_id"] for m in following], tc_ids)
            elif msg["role"] == "tool":
                seen_tool_ids.add(msg["tool_call_id"])

        self.assertEqual(seen_tc_ids, {"tc_keep"})
        self.assertEqual(seen_tool_ids, {"tc_keep"})

        # 1) OpenAI payload builder
        oa_msgs = providers._build_openai_messages(corrupted, "System prompt.")
        self.assertEqual(oa_msgs[0], {"role": "system", "content": "System prompt."})
        oa_tc_ids = [
            tc["id"]
            for m in oa_msgs
            if m.get("role") == "assistant" and m.get("tool_calls")
            for tc in m["tool_calls"]
        ]
        oa_tool_ids = [m["tool_call_id"] for m in oa_msgs if m.get("role") == "tool"]
        self.assertEqual(oa_tc_ids, ["tc_keep"])
        self.assertEqual(oa_tool_ids, ["tc_keep"])
        # Ensure arguments are serialized JSON strings
        oa_asst = [m for m in oa_msgs if m.get("role") == "assistant" and m.get("tool_calls")][0]
        self.assertIsInstance(oa_asst["tool_calls"][0]["function"]["arguments"], str)
        self.assertEqual(json.loads(oa_asst["tool_calls"][0]["function"]["arguments"]), {"command": "echo keep"})

        # 2) Anthropic payload builder
        ant_sys, ant_msgs = providers._build_anthropic_messages(corrupted, "System prompt.")
        self.assertEqual(ant_sys, ["System prompt."])
        self.assertEqual(ant_msgs[0]["role"], "user")
        # Consecutive same roles must be coalesced (no two adjacent messages with same role)
        for a, b in zip(ant_msgs, ant_msgs[1:]):
            self.assertNotEqual(a["role"], b["role"])
        ant_use_ids: list[str] = []
        ant_res_ids: list[str] = []
        found_thinking = False
        for m in ant_msgs:
            if isinstance(m["content"], list):
                for blk in m["content"]:
                    if blk.get("type") == "tool_use":
                        ant_use_ids.append(blk["id"])
                        self.assertIsInstance(blk["input"], dict)
                    elif blk.get("type") == "tool_result":
                        ant_res_ids.append(blk["tool_use_id"])
                    elif blk.get("type") == "thinking":
                        found_thinking = True
        self.assertEqual(ant_use_ids, ["tc_keep"])
        self.assertEqual(ant_res_ids, ["tc_keep"])
        self.assertTrue(found_thinking)

        # 3) Gemini payload builder
        gem_sys, gem_contents = providers._build_gemini_contents(corrupted, "System prompt.")
        self.assertEqual(gem_sys, ["System prompt."])
        self.assertEqual(gem_contents[0]["role"], "user")
        for a, b in zip(gem_contents, gem_contents[1:]):
            self.assertNotEqual(a["role"], b["role"])
        fc_parts = [
            p
            for c in gem_contents
            if c["role"] == "model"
            for p in c["parts"]
            if "functionCall" in p
        ]
        fr_parts = [
            p
            for c in gem_contents
            if c["role"] == "user"
            for p in c["parts"]
            if "functionResponse" in p
        ]
        self.assertEqual(len(fc_parts), 1)
        self.assertEqual(len(fr_parts), 1)
        self.assertEqual(fc_parts[0]["functionCall"]["id"], "tc_keep")
        self.assertEqual(fc_parts[0].get("thoughtSignature"), "gem_sig_keep")
        self.assertEqual(fr_parts[0]["functionResponse"]["id"], "tc_keep")

    def test_legacy_plain_transcript_and_save_resume_history_export(self) -> None:
        # 1) parse_valid_transcript accepts legacy plain + canonical structured + user images
        legacy = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]
        self.assertEqual(providers.parse_valid_transcript(json.dumps(legacy)), legacy)

        structured_with_images = [
            {"role": "user", "content": "inspect image", "images": [{"path": "/tmp/a.png", "mime": "image/png"}]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"command": "ls"}}],
                "thinking": [{"type": "thinking", "thinking": "hmm", "signature": "s"}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "file.txt\n[exit_code: 0]"},
            {"role": "assistant", "content": "I see file.txt."},
        ]
        parsed_struct = providers.parse_valid_transcript(json.dumps(structured_with_images))
        self.assertIsNotNone(parsed_struct)
        assert parsed_struct is not None
        self.assertEqual(parsed_struct[0]["images"], [{"path": "/tmp/a.png", "mime": "image/png"}])
        self.assertEqual(parsed_struct[2]["name"], "bash")  # default name applied

        # Reject malformed / invalid transcripts
        for bad in (
            None,
            "",
            "not json",
            "{}",
            "[]",
            json.dumps([{"role": "system", "content": "nope"}]),
            json.dumps([{"role": "user", "content": "   "}]),
            json.dumps([{"role": "user", "content": 123}]),
            json.dumps([{"role": "assistant", "content": None}]),
            json.dumps([{"role": "tool", "content": "missing id"}]),
            json.dumps([{"role": "user", "content": "ok", "images": [{"path": "x.png"}]}]),
        ):
            self.assertIsNone(providers.parse_valid_transcript(bad), f"Expected rejection for {bad!r}")

        # 2) Session commands (/save, /resume, /history, /export, /context, /undo, /trim, /retry)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sess, out = self._make_session(base)
            try:
                structured_history: list[dict[str, Any]] = [
                    {"role": "user", "content": "[session: cwd=/w]\n\nfirst question"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "call_1", "name": "bash", "arguments": {"command": "echo one"}}],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "name": "bash", "content": "one\n[exit_code: 0]"},
                    {"role": "assistant", "content": "First answer."},
                    {"role": "user", "content": "[runtime: turn=2]\n\nsecond question"},
                    {
                        "role": "assistant",
                        "content": "Checking two.",
                        "tool_calls": [{"id": "call_2", "name": "bash", "arguments": {"command": "echo two"}}],
                    },
                    {"role": "tool", "tool_call_id": "call_2", "name": "bash", "content": "two\n[exit_code: 0]"},
                    {"role": "assistant", "content": "Second answer."},
                ]
                sess.messages = [dict(m) for m in structured_history]

                # /context reports logical user turn count (2) and includes tool output + args in char count
                out.clear()
                sess.handle_line("/context")
                ctx_out = "\n".join(out)
                self.assertIn("2 turns", ctx_out)
                expected_size = vela.message_text_size(structured_history)
                self.assertGreater(expected_size, sum(len(m["content"]) for m in structured_history if m["role"] in ("user", "assistant")))
                self.assertIn(f"{expected_size:,} characters", ctx_out)

                # /save & /resume round-trip structured transcript
                out.clear()
                sess.handle_line("/save struct_snap")
                self.assertTrue(any("Saved locally" in line for line in out))
                sess.handle_line("/new")
                self.assertEqual(sess.messages, [])
                out.clear()
                sess.handle_line("/resume struct_snap")
                self.assertIn("Restored 2 turns", "\n".join(out))
                self.assertEqual(len(sess.messages), 8)
                self.assertEqual(sess.messages[2]["role"], "tool")

                # Legacy plain snapshot also resumes cleanly
                legacy_path = sess.data_dir / "sessions" / "legacy_snap.json"
                legacy_path.write_text(
                    json.dumps({"model": sess.model, "cwd": str(sess.cwd), "messages": legacy}),
                    encoding="utf-8",
                )
                out.clear()
                sess.handle_line("/resume legacy_snap")
                self.assertIn("Restored 1 turns", "\n".join(out))
                self.assertEqual(sess.messages, legacy)

                # Restore structured history for /history, /export, /retry, /trim, /undo
                sess.handle_line("/resume struct_snap")

                # /history 1 shows last logical turn including tool call and tool summary
                out.clear()
                sess.handle_line("/history 1")
                hist_out = "\n".join(out)
                self.assertNotIn("first question", hist_out)
                self.assertIn("second question", hist_out)
                self.assertIn("echo two", hist_out)
                self.assertIn("tool (bash)>", hist_out)
                self.assertIn("Second answer.", hist_out)

                # /export renders Markdown with user, assistant + tool calls, and tool results
                out.clear()
                sess.handle_line("/export struct_exp")
                exp_path = sess.data_dir / "exports" / "struct_exp.md"
                self.assertTrue(exp_path.exists())
                md = exp_path.read_text(encoding="utf-8")
                self.assertIn("## user", md)
                self.assertIn("## assistant", md)
                self.assertIn("echo one", md)
                self.assertIn("## tool (bash)", md)
                self.assertIn("two\n[exit_code: 0]", md)

                # /retry re-sends last logical user turn without double prefixes and replaces structured exchange
                captured_retry: list[list[dict[str, Any]]] = []

                def fake_stream(model_spec, messages, env_path, system_prompt="", **kwargs):
                    captured_retry.append([dict(m) for m in messages])
                    return {
                        "reply": "Retried second answer.",
                        "tokens": 100,
                        "input_tokens": 80,
                        "output_tokens": 20,
                        "usd": 0.0,
                        "elapsed_ms": 100,
                        "finish_reason": "stop",
                        "transcript_messages": [dict(m) for m in messages],
                    }

                with mock.patch.object(providers, "stream_model_messages", side_effect=fake_stream):
                    sess.handle_line("/retry")

                self.assertEqual(len(captured_retry), 1)
                self.assertEqual(len(captured_retry[0]), 5)  # 4 messages from turn 1 + new user msg for turn 2
                self.assertTrue(captured_retry[0][-1]["content"].endswith("\n\nsecond question"))
                self.assertEqual(captured_retry[0][-1]["content"].count("[runtime:"), 0)  # last_turn_stats is None -> [session:]
                self.assertEqual(sess.messages[-1]["content"], "Retried second answer.")

                # /retry failure restores entire structured exchange untouched
                sess.handle_line("/resume struct_snap")
                with mock.patch.object(
                    providers,
                    "stream_model_messages",
                    side_effect=providers.TurnExecutionError("boom", partial_result={}, interrupted=False),
                ):
                    sess.handle_line("/retry")
                self.assertEqual(len(sess.messages), 8)
                self.assertEqual(sess.messages[-1]["content"], "Second answer.")

                # Restore full 2-turn structured history and test /trim 1
                sess.handle_line("/resume struct_snap")
                out.clear()
                sess.handle_line("/trim 1")
                self.assertIn("1 turns kept", "\n".join(out))
                self.assertEqual(vela.count_user_turns(sess.messages), 1)
                self.assertEqual(len(sess.messages), 4)
                self.assertIn("second question", sess.messages[0]["content"])

                # Restore full 2-turn structured history and test /undo
                sess.handle_line("/resume struct_snap")
                out.clear()
                sess.handle_line("/undo")
                self.assertIn("1 turns kept", "\n".join(out))
                self.assertEqual(vela.count_user_turns(sess.messages), 1)
                self.assertEqual(len(sess.messages), 4)
                self.assertIn("first question", sess.messages[0]["content"])
                self.assertEqual(sess.messages[-1]["content"], "First answer.")
            finally:
                sess.close()

    def test_intermediate_narration_not_duplicated_in_persisted_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            def fake_bash(name, raw_args, preset, cwd, on_event, transcript_path=None, deadline=None):
                return ({"command": "echo hi"}, "hi\n[exit_code: 0]", False)

            # A) Normal completion: round 0 narrates + calls tool, round 1 emits final text
            sess, _ = self._make_session(base, model="openai_api:gpt-4o", env_text="OPENAI_API_KEY=sk-test\n")
            try:
                rc = {"n": 0}

                def fake_sse_normal(url, *, headers, payload, timeout_s=600.0):
                    r = rc["n"]
                    rc["n"] += 1
                    if r == 0:
                        yield {
                            "choices": [{
                                "delta": {
                                    "content": "Checking files...",
                                    "tool_calls": [{
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {"name": "bash", "arguments": '{"command": "echo hi"}'},
                                    }],
                                },
                                "finish_reason": "tool_calls",
                            }]
                        }
                    else:
                        yield {"choices": [{"delta": {"content": "Found hi."}, "finish_reason": "stop"}]}

                with (
                    mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_normal),
                    mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
                ):
                    full_reply = sess._turn("check files")

                self.assertIsNotNone(full_reply)
                assert full_reply is not None
                self.assertIn("Checking files...", full_reply)
                self.assertIn("Found hi.", full_reply)
                self.assertEqual([m["role"] for m in sess.messages], ["user", "assistant", "tool", "assistant"])
                self.assertEqual(sess.messages[1]["content"], "Checking files...")
                self.assertEqual(sess.messages[3]["content"], "Found hi.")
                self.assertNotIn("Checking files...", sess.messages[3]["content"])
            finally:
                sess.close()

            # B) Headless max_rounds=1 after narration + tool call: no duplicate trailing assistant entry
            sess_mr, _ = self._make_session(base, model="openai_api:gpt-4o", env_text="OPENAI_API_KEY=sk-test\n")
            stdout_mr = io.StringIO()
            stderr_mr = io.StringIO()

            def fake_sse_tool_only(url, *, headers, payload, timeout_s=600.0):
                yield {
                    "choices": [{
                        "delta": {
                            "content": "Checking files...",
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_mr",
                                "function": {"name": "bash", "arguments": '{"command": "echo hi"}'},
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }]
                }

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_tool_only),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                exit_mr = vela.run_headless(
                    sess_mr,
                    "check files",
                    output_format="json",
                    max_rounds=1,
                    stdout=stdout_mr,
                    stderr=stderr_mr,
                )

            self.assertEqual(exit_mr, 0)
            data_mr = json.loads(stdout_mr.getvalue().strip())
            self.assertEqual(data_mr["reply"], "Checking files...")
            self.assertEqual([m["role"] for m in data_mr["transcript"]], ["user", "assistant", "tool"])
            self.assertEqual(data_mr["transcript"][1]["content"], "Checking files...")

            # C) Headless error on round 1 after round 0 narration + tool call: no duplicate trailing assistant entry
            sess_err, _ = self._make_session(base, model="openai_api:gpt-4o", env_text="OPENAI_API_KEY=sk-test\n")
            stdout_err = io.StringIO()
            stderr_err = io.StringIO()
            err_rc = {"n": 0}

            def fake_sse_fail_r1(url, *, headers, payload, timeout_s=600.0):
                r = err_rc["n"]
                err_rc["n"] += 1
                if r == 0:
                    yield {
                        "choices": [{
                            "delta": {
                                "content": "Checking files...",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_err",
                                    "function": {"name": "bash", "arguments": '{"command": "echo hi"}'},
                                }],
                            },
                            "finish_reason": "tool_calls",
                        }]
                    }
                else:
                    raise RuntimeError("upstream boom")

            with (
                mock.patch.object(providers, "_iter_sse_json", side_effect=fake_sse_fail_r1),
                mock.patch.object(providers, "_execute_bash_call", side_effect=fake_bash),
            ):
                exit_err = vela.run_headless(
                    sess_err,
                    "check files",
                    output_format="json",
                    stdout=stdout_err,
                    stderr=stderr_err,
                )

            self.assertEqual(exit_err, 1)
            data_err = json.loads(stdout_err.getvalue().strip())
            self.assertFalse(data_err["ok"])
            self.assertEqual(data_err["reply"], "Checking files...")
            self.assertEqual([m["role"] for m in data_err["transcript"]], ["user", "assistant", "tool"])
            self.assertEqual(data_err["transcript"][1]["content"], "Checking files...")

    def test_anthropic_coalescing_never_places_thinking_after_text(self) -> None:
        edited_transcript: list[dict[str, Any]] = [
            {"role": "user", "content": "start"},
            # Plain text assistant followed directly by assistant with thinking + tool_calls (e.g. user turn deleted)
            {"role": "assistant", "content": "Earlier plain answer."},
            {
                "role": "assistant",
                "content": "Now checking.",
                "thinking": [
                    {"type": "thinking", "thinking": "second thought", "signature": "sig_2"},
                    {"type": "redacted_thinking", "data": "opaque_2"},
                ],
                "tool_calls": [{"id": "tc_1", "name": "bash", "arguments": {"command": "ls"}}],
            },
            {"role": "tool", "tool_call_id": "tc_1", "name": "bash", "content": "a.py\n[exit_code: 0]"},
            # Structured assistant with thinking + text followed by another assistant with thinking + text
            {
                "role": "assistant",
                "content": "Part one.",
                "thinking": [{"type": "thinking", "thinking": "first thought", "signature": "sig_1"}],
            },
            {
                "role": "assistant",
                "content": "Part two.",
                "thinking": [{"type": "redacted_thinking", "data": "opaque_3"}],
            },
        ]

        _, ant_msgs = providers._build_anthropic_messages(edited_transcript, "sys")
        assistant_msgs = [m for m in ant_msgs if m["role"] == "assistant"]
        self.assertEqual(len(assistant_msgs), 2)

        for asst in assistant_msgs:
            blocks = asst["content"]
            self.assertIsInstance(blocks, list)
            seen_non_thinking = False
            for blk in blocks:
                is_thinking = blk.get("type") in ("thinking", "redacted_thinking")
                if is_thinking:
                    self.assertFalse(
                        seen_non_thinking,
                        f"Thinking block appeared after non-thinking block: {blocks!r}",
                    )
                else:
                    seen_non_thinking = True

        # First merged assistant retains both texts and tool_use, without illegal mid-list thinking blocks
        first_types = [b["type"] for b in assistant_msgs[0]["content"]]
        self.assertEqual(first_types, ["text", "text", "tool_use"])

        # Second merged assistant preserves its leading thinking block and both texts, stripping trailing redacted_thinking
        second_types = [b["type"] for b in assistant_msgs[1]["content"]]
        self.assertEqual(second_types, ["thinking", "text", "text"])


if __name__ == "__main__":
    unittest.main()
