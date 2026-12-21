from __future__ import annotations
import base64
import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import providers  # noqa: E402


class TestParsers(unittest.TestCase):
    def test_parse_agy_models_json(self) -> None:
        raw = json.dumps([
            {"id": "gemini-4-neon", "name": "Gemini 4 Neon"},
            {"slug": "gemini-4-hydrogen", "display_name": "Gemini 4 Hydrogen"},
        ])
        models = providers.parse_agy_models_output(raw)
        self.assertEqual([m["id"] for m in models], ["google_oauth:gemini-4-neon", "google_oauth:gemini-4-hydrogen"])
        self.assertEqual(models[0]["name"], "Gemini 4 Neon")

    def test_parse_agy_models_text_table_with_ansi_and_glog(self) -> None:
        raw = (
            "W1217 19:14:44.153497 1 admin_settings.go:1733] warning line\n"
            "\x1b[1mMODEL ID                          NAME                      SUPPORTED EFFORT TIERS\x1b[0m\n"
            "-----------------------------------------------------------------------------------------\n"
            "gemini-4-neon                     Gemini 4 Neon             low, medium, high, xhigh\n"
            "gemini-4-carbon                   Gemini 4 Carbon           low, medium, high\n"
            "orchestrator-carbon               Orchestrator (Carbon)     -\n"
        )
        models = providers.parse_agy_models_output(raw)
        ids = [m["id"] for m in models]
        self.assertEqual(ids, [
            "google_oauth:gemini-4-neon",
            "google_oauth:gemini-4-carbon",
            "google_oauth:orchestrator-carbon",
        ])
        self.assertEqual(models[0]["name"], "Gemini 4 Neon")

    def test_parse_codex_models_cache_skips_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "models_cache.json"
            cache_path.write_text(json.dumps({
                "models": [
                    {"slug": "gpt-5.4", "display_name": "GPT-5.4", "visibility": "list"},
                    {"slug": "internal-hidden", "display_name": "Hidden", "visibility": "hidden"},
                    {"slug": "gpt-6.3-astra", "display_name": "GPT-6.3 Astra", "visibility": "list"},
                ]
            }), encoding="utf-8")
            models = providers.parse_codex_models_cache(cache_path)
            self.assertEqual([m["id"] for m in models], ["chatgpt_oauth:gpt-5.4", "chatgpt_oauth:gpt-6.3-astra"])
            self.assertEqual(models[1]["name"], "GPT-6.3 Astra")

    def test_parse_codex_tokens_used_and_quota_parsers(self) -> None:
        self.assertEqual(providers.parse_codex_tokens_used("foo\ntokens used\n28,522\n"), 28522)
        self.assertIsNone(providers.parse_codex_tokens_used("no tokens line"))

        rl = providers.parse_codex_rate_limits({
            "rateLimits": {
                "planType": "pro",
                "primary": {"usedPercent": 22, "windowDurationMins": 10080, "resetsAt": 1797896811},
                "credits": {"hasCredits": True, "balance": "51770.59"},
            }
        })
        self.assertEqual(rl["label"], "ChatGPT OAuth (PRO)")
        self.assertIn("78.0% weekly left", rl["summary"])
        self.assertIn("51,771 cr", rl["summary"])
        self.assertEqual(rl["buckets"][0]["remaining_pct"], 78.0)

        agy = providers.parse_agy_usage_json(json.dumps({
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [{
                        "name": "Gemini Models",
                        "buckets": [{"window": "weekly", "remaining_fraction": 0.84349, "reset_time": "2026-12-24T23:35:59Z"}],
                    }]
                }
            },
        }))
        self.assertIsNotNone(agy)
        self.assertIn("84.3% wk", agy["summary"])
        self.assertEqual(agy["buckets"][0]["remaining_pct"], 84.3)


class TestDiscoveryAndRouting(unittest.TestCase):
    def setUp(self) -> None:
        providers.invalidate_model_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.env_path = Path(self.tmp.name) / ".env"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_multi_credential_union_and_error_isolation(self) -> None:
        self.env_path.write_text('OPENROUTER_API_KEY="or-key"\nOPENAI_API_KEY="oa-key"\n', encoding="utf-8")

        statuses = [
            {"id": "chatgpt_oauth", "label": "ChatGPT OAuth (Codex)", "kind": "oauth", "authenticated": True, "installed": True},
            {"id": "google_oauth", "label": "Google Gemini OAuth (AGY)", "kind": "oauth", "authenticated": True, "installed": True},
            {"id": "openrouter", "label": "OpenRouter API Key", "kind": "api_key", "authenticated": True, "installed": True},
            {"id": "openai_api", "label": "OpenAI API Key", "kind": "api_key", "authenticated": True, "installed": True},
            {"id": "gemini_api", "label": "Gemini API Key", "kind": "api_key", "authenticated": False, "installed": True},
            {"id": "anthropic_api", "label": "Anthropic API Key", "kind": "api_key", "authenticated": False, "installed": True},
        ]

        with (
            mock.patch.object(providers, "get_all_provider_statuses", return_value=statuses),
            mock.patch.object(providers, "_fetch_chatgpt_oauth_models", return_value=[{"id": "chatgpt_oauth:gpt-5.4", "slug": "gpt-5.4", "name": "GPT-5.4", "provider": "chatgpt_oauth"}]),
            mock.patch.object(providers, "_fetch_google_oauth_models", return_value=[{"id": "google_oauth:gemini-4-neon", "slug": "gemini-4-neon", "name": "Gemini 4 Neon", "provider": "google_oauth"}]),
            mock.patch.object(providers, "_fetch_openrouter_models", return_value=[{"id": "openrouter:deepseek/deepseek-v4", "slug": "deepseek/deepseek-v4", "name": "DeepSeek V4", "provider": "openrouter"}]),
            mock.patch.object(providers, "_fetch_openai_api_models", side_effect=RuntimeError("401 invalid key")),
        ):
            res = providers.discover_all_models(self.env_path, force_refresh=True)

        model_ids = [m["id"] for m in res["models"]]
        self.assertIn("chatgpt_oauth:gpt-5.4", model_ids)
        self.assertIn("google_oauth:gemini-4-neon", model_ids)
        self.assertIn("openrouter:deepseek/deepseek-v4", model_ids)
        self.assertNotIn("gemini_api:gemini-2.5-pro", model_ids)

        by_id = {p["id"]: p for p in res["providers"]}
        self.assertEqual(by_id["openai_api"]["error"], "401 invalid key")
        self.assertEqual(by_id["chatgpt_oauth"]["count"], 1)
        self.assertEqual(by_id["google_oauth"]["count"], 1)
        self.assertEqual(by_id["openrouter"]["count"], 1)

    def test_call_model_routing_all_providers(self) -> None:
        self.env_path.write_text(
            'OPENROUTER_API_KEY="or-k"\nOPENAI_API_KEY="oa-k"\nGEMINI_API_KEY="gm-k"\nANTHROPIC_API_KEY="an-k"\n',
            encoding="utf-8",
        )

        with (
            mock.patch.object(providers, "_call_chatgpt_oauth", return_value="codex-ok") as m_codex,
            mock.patch.object(providers, "_call_google_oauth", return_value="agy-ok") as m_agy,
            mock.patch.object(providers, "_call_openrouter_api", return_value="or-ok") as m_or,
            mock.patch.object(providers, "_call_openai_api", return_value="oa-ok") as m_oa,
            mock.patch.object(providers, "_call_gemini_api", return_value="gm-ok") as m_gm,
            mock.patch.object(providers, "_call_anthropic_api", return_value="an-ok") as m_an,
        ):
            r1 = providers.call_model("chatgpt_oauth:gpt-5.4", "hi", self.env_path)
            r2 = providers.call_model("google_oauth:gemini-4-neon", "hi", self.env_path)
            r3 = providers.call_model("openrouter:openrouter/auto", "hi", self.env_path)
            r4 = providers.call_model("openai_api:gpt-4.1", "hi", self.env_path)
            r5 = providers.call_model("gemini_api:gemini-2.5-pro", "hi", self.env_path)
            r6 = providers.call_model("anthropic_api:claude-sonnet-4", "hi", self.env_path)

        self.assertEqual(r1["reply"], "codex-ok")
        self.assertEqual(r2["reply"], "agy-ok")
        self.assertEqual(r3["reply"], "or-ok")
        self.assertEqual(r4["reply"], "oa-ok")
        self.assertEqual(r5["reply"], "gm-ok")
        self.assertEqual(r6["reply"], "an-ok")
        m_codex.assert_called_once()
        m_agy.assert_called_once()
        m_or.assert_called_once()
        m_oa.assert_called_once()
        m_gm.assert_called_once()
        m_an.assert_called_once()


class TestOAuthAndMultiTurn(unittest.TestCase):
    def setUp(self) -> None:
        providers.invalidate_model_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.env_path = Path(self.tmp.name) / ".env"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_generate_pkce_pair_s256(self) -> None:
        verifier, challenge = providers.generate_pkce_pair()
        expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
        self.assertEqual(challenge, expected)
        self.assertNotIn("=", challenge)

    def test_openrouter_pkce_ignores_favicon_before_callback(self) -> None:
        captured_url: dict[str, str] = {}
        ready = threading.Event()

        def on_url(url: str) -> None:
            captured_url["url"] = url
            ready.set()

        def browser_sim() -> None:
            self.assertTrue(ready.wait(timeout=3.0))
            from urllib.parse import parse_qs, urlsplit
            qs = parse_qs(urlsplit(captured_url["url"]).query)
            cb = qs["callback_url"][0]
            base = cb.rsplit("/callback", 1)[0]
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{base}/favicon.ico", timeout=2.0) as fav:
                self.assertEqual(fav.status, 204)
            with opener.open(f"{cb}?code=abc999", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)

        t = threading.Thread(target=browser_sim, daemon=True)
        t.start()
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(providers, "exchange_openrouter_code", return_value="sk-or-v1-test123") as m_ex,
        ):
            key = providers.login_openrouter_pkce(self.env_path, timeout_s=5.0, open_browser=False, on_url=on_url)
        t.join(timeout=2.0)

        self.assertEqual(key, "sk-or-v1-test123")
        m_ex.assert_called_once()
        self.assertEqual(m_ex.call_args[0][0], "abc999")
        self.assertEqual(providers.read_env_dict(self.env_path).get("OPENROUTER_API_KEY"), "sk-or-v1-test123")

    def test_logout_openrouter_clears_env_file_and_process_env(self) -> None:
        self.env_path.write_text('OPENROUTER_API_KEY="sk-or-v1-old"\n', encoding="utf-8")
        with (
            mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-v1-old"}, clear=False),
            mock.patch.object(providers, "_check_chatgpt_oauth_status", return_value={"id": "chatgpt_oauth", "label": "ChatGPT", "kind": "oauth", "installed": True, "authenticated": False}),
            mock.patch.object(providers, "_check_google_oauth_status", return_value={"id": "google_oauth", "label": "Google", "kind": "oauth", "installed": True, "authenticated": False}),
        ):
            providers.logout_oauth("openrouter", self.env_path)
            self.assertNotIn("OPENROUTER_API_KEY", os.environ)
            self.assertNotIn("OPENROUTER_API_KEY", providers.read_env_dict(self.env_path))
            statuses = {s["id"]: s for s in providers.get_all_provider_statuses(self.env_path)}
            self.assertFalse(statuses["openrouter"]["authenticated"])

    def test_call_model_messages_preserves_multiturn_history(self) -> None:
        self.env_path.write_text(
            'OPENROUTER_API_KEY="or-k"\nGEMINI_API_KEY="gm-k"\n',
            encoding="utf-8",
        )
        history = [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "follow up"},
        ]

        with mock.patch.object(
            providers, "_http_json", return_value={"choices": [{"message": {"content": "or-reply"}}]}
        ) as m_or:
            res_or = providers.call_model_messages("openrouter:openrouter/auto", history, self.env_path, system_prompt="Be concise")
        self.assertEqual(res_or["reply"], "or-reply")
        sent_or = m_or.call_args.kwargs["payload"]["messages"]
        self.assertEqual([m["role"] for m in sent_or], ["system", "user", "assistant", "user"])
        self.assertEqual(sent_or[1]["content"], "first question")
        self.assertEqual(sent_or[3]["content"], "follow up")

        with mock.patch.object(
            providers, "_http_json", return_value={"candidates": [{"content": {"parts": [{"text": "gm-reply"}]}}]}
        ) as m_gm:
            res_gm = providers.call_model_messages("gemini_api:gemini-2.5-pro", history, self.env_path, system_prompt="Be concise")
        self.assertEqual(res_gm["reply"], "gm-reply")
        gm_payload = m_gm.call_args.kwargs["payload"]
        self.assertEqual(gm_payload["systemInstruction"]["parts"][0]["text"], "Be concise")
        self.assertEqual([c["role"] for c in gm_payload["contents"]], ["user", "model", "user"])

        with mock.patch.object(providers, "_call_chatgpt_oauth", return_value="codex-reply") as m_codex:
            res_codex = providers.call_model_messages("chatgpt_oauth:gpt-5.4", history, self.env_path, system_prompt="Be concise")
        self.assertEqual(res_codex["reply"], "codex-reply")
        codex_prompt = m_codex.call_args[0][1]
        self.assertIn("first question", codex_prompt)
        self.assertIn("first answer", codex_prompt)
        self.assertIn("follow up", codex_prompt)


class _FakePipePopen:
    """Minimal stdin/stdout fake for Popen-based CLI streaming tests."""

    def __init__(self, handler, static_lines=None):
        import io
        import queue

        self._handler = handler
        self._out_q = queue.Queue()
        self._use_static = static_lines is not None
        self._static_lines = list(static_lines or [])
        self.returncode = None
        self.stderr = io.StringIO("")
        self.terminated = False

        outer = self

        class _Stdin:
            def write(self, data):
                for raw in data.splitlines():
                    raw = raw.strip()
                    if raw:
                        msg = json.loads(raw)
                        for resp in outer._handler(msg):
                            outer._out_q.put(json.dumps(resp) + "\n")

            def flush(self):
                pass

            def close(self):
                pass

        class _Stdout:
            def readline(self):
                if outer._static_lines:
                    return outer._static_lines.pop(0)
                if outer._use_static:
                    return ""
                item = outer._out_q.get(timeout=2)
                return "" if item is None else item

            def __iter__(self):
                return iter(self.readline, "")

            def close(self):
                pass

        self.stdin = _Stdin()
        self.stdout = _Stdout()

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0
        self._out_q.put(None)

    def kill(self):
        self.terminate()

    def wait(self, timeout=None):
        self.returncode = 0 if self.returncode is None else self.returncode
        return self.returncode


class TestStreaming(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env_path = self.root / ".env"
        self.env_path.write_text(
            "OPENROUTER_API_KEY=sk-or-test\nGEMINI_API_KEY=gk-test\nANTHROPIC_API_KEY=ak-test\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_clean_shell_command_unwraps_powershell(self) -> None:
        raw = '"C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -Command \'ls -la\''
        self.assertEqual(providers._clean_shell_command(raw), "ls -la")
        self.assertEqual(providers._clean_shell_command("git status"), "git status")

    def test_codex_app_server_streams_deltas_tools_and_reuses_thread(self) -> None:
        starts = []

        def rpc_handler(msg):
            method = msg.get("method")
            req_id = msg.get("id")
            if method == "initialize":
                return [{"id": req_id, "result": {"userAgent": "codex-test"}}]
            if method == "thread/start":
                starts.append(msg.get("params"))
                return [{"id": req_id, "result": {"thread": {"id": "thr_123"}}}]
            if method == "turn/start":
                turn_no = len(starts)
                return [
                    {"id": req_id, "result": {"turn": {"id": f"turn_{turn_no}", "status": "inProgress"}}},
                    {"method": "turn/started", "params": {"threadId": "thr_123"}},
                    {"method": "item/started", "params": {"item": {"id": "i1", "type": "reasoning"}}},
                    {"method": "item/started", "params": {"item": {"id": "i2", "type": "commandExecution", "command": '"powershell.exe" -Command \'dir\''}}},
                    {"method": "item/agentMessage/delta", "params": {"itemId": "i3", "delta": "Hello "}},
                    {"method": "item/agentMessage/delta", "params": {"itemId": "i3", "delta": "world!"}},
                    {"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": {"totalTokens": 321}}}},
                    {"method": "account/rateLimits/updated", "params": {"rateLimits": {"primary": {"usedPercent": 4}}}},
                    {"method": "turn/completed", "params": {"turn": {"id": f"turn_{turn_no}", "status": "completed"}}},
                ]
            return []

        fake_proc = _FakePipePopen(rpc_handler)
        events = []
        session = providers.CodexAppServerSession(cwd=self.root, sandbox="read-only")
        with mock.patch.object(providers, "find_codex_bin", return_value="C:\\codex.exe"), \
             mock.patch("providers.subprocess.Popen", return_value=fake_proc) as m_popen:
            res1 = providers.stream_model_messages(
                "chatgpt_oauth:gpt-6.3-astra",
                [{"role": "user", "content": "hi"}],
                self.env_path,
                system_prompt="Be concise",
                cwd=self.root,
                sandbox="read-only",
                on_event=events.append,
                codex_session=session,
            )
            res2 = providers.stream_model_messages(
                "chatgpt_oauth:gpt-6.3-astra",
                [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello world!"}, {"role": "user", "content": "next"}],
                self.env_path,
                system_prompt="Be concise",
                cwd=self.root,
                sandbox="read-only",
                codex_session=session,
            )
            session.close()

        self.assertEqual(m_popen.call_count, 1)
        self.assertEqual(len(starts), 1)
        self.assertEqual(res1["reply"], "Hello world!")
        self.assertEqual(res1["tokens"], 321)
        self.assertEqual(res1["rate_limit_used_pct"], 4)
        self.assertEqual(res2["reply"], "Hello world!")
        deltas = [e["text"] for e in events if e.get("type") == "delta"]
        self.assertEqual(deltas, ["Hello ", "world!"])
        tools = [e["command"] for e in events if e.get("type") == "tool_start"]
        self.assertEqual(tools, ["dir"])
        self.assertTrue(fake_proc.terminated)

    def test_freehand_reuses_codex_thread_with_stable_base_instructions(self):
        import vela
        starts, turns = [], []
        replies = iter(["First answer", "Second answer", "Fresh reply"])

        def rpc(msg):
            response = {"id": msg.get("id"), "result": {}}
            if msg.get("method") == "thread/start":
                starts.append(msg["params"])
                response["result"] = {"thread": {"id": str(len(starts))}}
            if msg.get("method") == "turn/start":
                turns.append(msg["params"])
                response["result"] = {"turn": {"id": str(len(turns))}}
                return [
                    response,
                    {"method": "item/agentMessage/delta", "params": {"delta": next(replies)}},
                    {"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": {"totalTokens": 100, "inputTokens": 80, "outputTokens": 20}}}},
                    {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
                ]
            return [response] if "id" in msg else []

        with (mock.patch.object(providers, "get_all_provider_statuses", return_value=[]),
              mock.patch.object(providers, "find_codex_bin", return_value="fake"),
              mock.patch("providers.subprocess.Popen", return_value=_FakePipePopen(rpc))):
            session = vela.VelaSession(
                initial_model="chatgpt_oauth:test", cwd=self.root, state_path=self.root / "state",
                data_dir=self.root / "data",
                input_fn=mock.Mock(side_effect=["first question", "follow up", "/new", "hello", "/exit"]),
                out_fn=mock.Mock(), delta_fn=mock.Mock(), stream_tty=False)
            session.run()
        expected_prompt = vela.build_freehand_prompt(session.cwd, session.transcript_path)
        self.assertEqual([turn["threadId"] for turn in turns], ["1", "1", "2"])
        self.assertNotIn("First answer", turns[1]["input"][0]["text"])
        self.assertIn("100 tok (80 in / 20 out)", turns[1]["input"][0]["text"])
        self.assertTrue(turns[1]["input"][0]["text"].endswith("follow up"))
        self.assertEqual([s["baseInstructions"] for s in starts], [expected_prompt, expected_prompt])
        self.assertTrue(all("developerInstructions" not in s for s in starts))
        self.assertTrue(all(s["sandbox"] == "danger-full-access" for s in starts))
        self.assertTrue(all(s["approvalPolicy"] == "never" for s in starts))
        self.assertTrue(all(s["config"] == {"mcp_servers": {}} for s in starts))

    def test_interrupted_codex_turn_discards_partial_reply(self):
        for end in ({"_eof": True}, {"method": "turn/completed", "params": {"turn": {"status": "interrupted"}}}):
            session = providers.CodexAppServerSession(cwd=self.root)
            session._notifs.put({"method": "item/agentMessage/delta", "params": {"delta": "Step\nVELA_CONTINUE"}})
            session._notifs.put(end)
            with (mock.patch.object(session, "_ensure_thread", return_value="thread"),
                  mock.patch.object(session, "_request", return_value={"turn": {"id": "1"}}),
                  self.assertRaises(RuntimeError)):
                session.run_turn("test", "check")

    def test_partial_google_response_does_not_allow_continuation(self):
        partial = {"event": "step_update", "step_update": {"text_delta": "Started\nVELA_CONTINUE"}}
        proc = _FakePipePopen(lambda _: [], static_lines=[json.dumps(partial) + "\n"])
        with (mock.patch.object(providers, "find_agy_bin", return_value="agy"),
              mock.patch("providers.subprocess.Popen", return_value=proc),
              mock.patch.object(proc, "wait", return_value=1),
              self.assertRaises(RuntimeError)):
            providers.stream_model_messages("google_oauth:test", [{"role":"user","content":"test"}],
                                            self.env_path, cwd=self.root)

    def test_stream_error_after_partial_text(self):
        lines = [b'data: {"error":{"message":"provider failed"}}\n']
        with mock.patch("providers.urllib.request.urlopen") as request:
            request.return_value.__enter__.return_value = lines
            with self.assertRaises(RuntimeError):
                list(providers._iter_sse_json("https://example.invalid", headers={}, payload={}))

    def test_google_oauth_streams_step_update_deltas(self) -> None:
        lines = [
            json.dumps({"event": "step_update", "step_update": {"state": "ACTIVE", "step_type": "agent_response", "text_delta": "Hi "}}) + "\n",
            json.dumps({"event": "step_update", "step_update": {"state": "DONE", "step_type": "agent_response", "text_delta": "there"}}) + "\n",
            json.dumps({"event": "result", "result": {"usage": {"total_tokens": 88}}}) + "\n",
        ]
        fake_proc = _FakePipePopen(lambda _m: [], static_lines=lines)
        events = []
        with mock.patch.object(providers, "find_agy_bin", return_value="C:\\agy.exe"), \
             mock.patch("providers.subprocess.Popen", return_value=fake_proc):
            res = providers.stream_model_messages(
                "google_oauth:gemini-4-neon-low",
                [{"role": "user", "content": "yo"}],
                self.env_path,
                cwd=self.root,
                on_event=events.append,
            )
        self.assertEqual(res["reply"], "Hi there")
        self.assertEqual(res["tokens"], 88)
        self.assertEqual([e["text"] for e in events if e.get("type") == "delta"], ["Hi ", "there"])

    def test_sse_streaming_openrouter_gemini_and_anthropic(self) -> None:
        class _FakeHTTPResp:
            def __init__(self, raw_lines):
                self._lines = [ln.encode("utf-8") for ln in raw_lines]

            def __iter__(self):
                return iter(self._lines)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        or_lines = [
            'data: {"choices":[{"delta":{"content":"A"}}]}\n',
            'data: {"choices":[{"delta":{"content":"B"}}]}\n',
            'data: {"choices":[],"usage":{"total_tokens":42}}\n',
            'data: [DONE]\n',
        ]
        events = []
        with mock.patch("providers.urllib.request.urlopen", return_value=_FakeHTTPResp(or_lines)):
            res_or = providers.stream_model_messages(
                "openrouter:openai/gpt-4o",
                [{"role": "user", "content": "test"}],
                self.env_path,
                on_event=events.append,
            )
        self.assertEqual(res_or["reply"], "AB")
        self.assertEqual(res_or["tokens"], 42)
        self.assertEqual([e["text"] for e in events if e.get("type") == "delta"], ["A", "B"])

        gem_lines = [
            'data: {"candidates":[{"content":{"parts":[{"text":"Gem "}]}}]}\n',
            'data: {"candidates":[{"content":{"parts":[{"text":"OK"}]}}],"usageMetadata":{"totalTokenCount":19}}\n',
        ]
        with mock.patch("providers.urllib.request.urlopen", return_value=_FakeHTTPResp(gem_lines)):
            res_gem = providers.stream_model_messages(
                "gemini_api:gemini-2.5-flash",
                [{"role": "user", "content": "test"}],
                self.env_path,
            )
        self.assertEqual(res_gem["reply"], "Gem OK")
        self.assertEqual(res_gem["tokens"], 19)

        ant_lines = [
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Cla"}}\n',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"ude"}}\n',
            'data: {"type":"message_delta","usage":{"output_tokens":15}}\n',
        ]
        with mock.patch("providers.urllib.request.urlopen", return_value=_FakeHTTPResp(ant_lines)):
            res_ant = providers.stream_model_messages(
                "anthropic_api:claude-sonnet-4-20250514",
                [{"role": "user", "content": "test"}],
                self.env_path,
            )
        self.assertEqual(res_ant["reply"], "Claude")
        self.assertEqual(res_ant["tokens"], 15)


if __name__ == "__main__":
    unittest.main()
