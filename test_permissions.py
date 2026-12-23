import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import providers
import vela
from test_providers import _FakePipePopen


class PermissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        with patch.object(providers, "get_all_provider_statuses", return_value=[]):
            self.s = vela.VelaSession(
                initial_model="chatgpt_oauth:gpt-6.3-astra",
                cwd=vela.CLI_DIR,
                state_path=tmp_path / "state.json",
                data_dir=tmp_path / "data",
                input_fn=Mock(side_effect=["yes", "", "no", "yes"]),
                out_fn=Mock(),
                delta_fn=Mock(),
                stream_tty=False,
            )
        self.addCleanup(self.s.close)

    def test_always_yolo_session_without_sandbox_or_confirm(self):
        s = self.s
        self.assertFalse(hasattr(s, "sandbox"))
        self.assertFalse(hasattr(s, "persist_enabled"))
        parent = vela.CLI_DIR.parent
        s.handle_line("/cwd ..")
        self.assertEqual(s.cwd, parent)
        self.assertFalse(hasattr(s, "sandbox"))
        with patch.object(providers, "stream_model_messages", return_value={"reply": "ok"}) as m_stream:
            s.handle_line("/review example")
        self.assertNotIn("sandbox", m_stream.call_args.kwargs)
        self.assertFalse(hasattr(s.codex_session, "confirm"))

    def test_google_uses_dangerously_skip_permissions_without_sandbox(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            agents_dir = Path(tmp) / "agents"
            with (
                patch.object(providers, "find_agy_bin", return_value="agy"),
                patch.object(
                    providers.subprocess, "Popen", side_effect=OSError("test launch")
                ) as launch,
            ):
                with self.assertRaises(providers.TurnExecutionError) as ctx:
                    providers._stream_google_oauth(
                        "demo", "prompt", Path.cwd(), agents_dir=agents_dir
                    )
                self.assertIsInstance(ctx.exception.__cause__, OSError)
                args = launch.call_args.args[0]
                self.assertIn("--dangerously-skip-permissions", args)
                self.assertIn("--agent", args)
                self.assertNotIn("--sandbox", args)
                self.assertNotIn("--mode", args)
                self.assertNotIn("plan", args)

    def test_unrelated_and_unsupported_requests_are_denied(self):
        session = providers.CodexAppServerSession(sandbox="workspace-write")
        session.thread_id = "live"
        session._active_turn_id = "now"
        session.confirm = Mock(return_value=True)
        with patch.object(session, "_send_json") as send:
            for thread, turn in (("other", "now"), ("live", "old"), ("live", "now")):
                session._answer_request(
                    {
                        "method": "item/commandExecution/requestApproval",
                        "id": 10,
                        "params": {"threadId": thread, "turnId": turn, "command": "echo test"},
                    },
                    {},
                )
                self.assertEqual(send.call_args.args[0]["result"], {"decision": "decline"})
            session._answer_request(
                {
                    "method": "item/permissions/requestApproval",
                    "id": 11,
                    "params": {"threadId": "live", "turnId": "now", "permissions": {"network": {"enabled": True}}},
                },
                {},
            )
            self.assertEqual(send.call_args.args[0]["result"], {"scope": "turn", "permissions": {}})
            session._answer_request({"method": "unknown", "id": "abc"}, {})
            self.assertEqual(send.call_args.args[0]["error"]["code"], -32601)
            session.confirm.assert_not_called()

    def test_redirected_input_uses_yolo_without_confirm(self):
        self.s.input_fn = input
        with (
            patch("sys.stdin.isatty", return_value=False),
            patch.object(providers, "stream_model_messages", return_value={"reply": "ok"}) as m_stream,
        ):
            self.s.handle_line("hello")
        self.assertNotIn("sandbox", m_stream.call_args.kwargs)
        self.assertFalse(hasattr(self.s.codex_session, "confirm"))

    def test_requests(self):
        starts, answers = [], []

        def rpc(m):
            if "method" not in m:
                answers.append(m)
                return []
            if "id" not in m:
                return []
            result = {"id": m["id"], "result": {}}
            if m["method"] == "thread/start":
                starts.append(m["params"])
                result["result"] = {"thread": {"id": "thread"}}
            if m["method"] == "turn/start":
                result["result"] = {"turn": {"id": "turn"}}
                requests = [
                    {
                        "method": f"item/{kind}/requestApproval",
                        "id": str(i),
                        "params": {
                            "threadId": "thread",
                            "turnId": "turn",
                            "command": "echo test",
                            "grantRoot": "D:/example",
                            "permissions": {"network": {"enabled": True}},
                        },
                    }
                    for i, kind in enumerate(
                        ["commandExecution", "fileChange", "permissions", "permissions"]
                    )
                ]
                return [
                    result,
                    *requests,
                    {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
                ]
            return [result]

        with (
            patch.object(providers, "find_codex_bin", return_value="fake"),
            patch.object(providers.subprocess, "Popen", return_value=_FakePipePopen(rpc)) as popen,
        ):
            self.s.handle_line("hello")
            self.s.handle_line("/review example")
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["cwd"], str(vela.CLI_DIR))
        self.assertEqual(starts[0]["sandbox"], "danger-full-access")
        self.assertEqual(starts[0]["approvalPolicy"], "never")
        self.assertEqual(starts[0]["config"], {"mcp_servers": {}})
        self.assertNotIn("approvalsReviewer", starts[0])
        self.assertNotIn("developerInstructions", starts[0])
        self.assertNotIn("network_access=true", " ".join(popen.call_args.args[0]))
        self.s.input_fn.assert_not_called()
        self.assertEqual(answers[0]["result"], {"decision": "decline"})
        self.assertEqual(answers[1]["result"], {"decision": "decline"})
        self.assertEqual(answers[2]["result"], {"scope": "turn", "permissions": {}})
        self.assertEqual(answers[3]["result"], {"scope": "turn", "permissions": {}})
        self.assertEqual(answers[4]["result"], {"decision": "decline"})
