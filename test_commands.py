import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from vela import VelaSession


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = []
        with patch("providers.get_all_provider_statuses", return_value=[]):
            self.s = VelaSession(cwd=self.root, initial_model="openai_api:a",
                                     state_path=self.root / "state.json", data_dir=self.root / "data",
                                     out_fn=self.log.append, delta_fn=lambda _: None)
        stream = patch("providers.stream_model_messages", return_value={"reply":"ok", "tokens":5})
        self.ask = stream.start()
        self.addCleanup(stream.stop)
        self.addCleanup(self.s.close)

    def send(self, *lines):
        for line in lines:
            self.assertTrue(self.s.handle_line(line))

    def test_local_commands(self):
        self.send("/", "/hlep", "/help resume", "/clear oops", "/mode nope", "/doctor")
        self.ask.assert_not_called()
        self.assertIn("/resume", "\n".join(self.log))
        self.assertIn("Unknown", "\n".join(self.log))

    def test_persist_one_task(self):
        self.ask.side_effect = [
            {"reply": "Reproduced the failure.\nVELA_CONTINUE", "tokens": 9},
            {"reply": "Patched the parser.\nVELA_CONTINUE", "tokens": 7},
            {"reply": "All three parser tests passed.\nVELA_DONE", "tokens": 6},
            {"reply": "ordinary response"},
        ]
        self.send("/mode edit", "/persist Fix parser")
        self.assertEqual(self.ask.call_count, 3)
        self.assertEqual(self.s.session_tokens, 22)
        for n, call in enumerate(self.ask.call_args_list):
            self.assertEqual(call.args[0], "openai_api:a")
            self.assertEqual(call.kwargs["sandbox"], "workspace-write")
            self.assertEqual(call.args[1][0]["content"], "Fix parser")
            self.assertEqual(len(call.args[1]), 2*n+1)
            self.assertIn("VELA_CONTINUE", call.kwargs["system_prompt"])
        self.send("ordinary prompt")
        self.assertNotIn("VELA_CONTINUE", self.ask.call_args.kwargs["system_prompt"])

    def test_persist_controls(self):
        self.send("/persist", "/persist status", "/persist on")
        self.ask.assert_not_called()
        self.ask.return_value = {"reply":"Need a decision.\nVELA_BLOCKED"}
        self.send("check this")
        self.ask.assert_called_once()
        self.assertIn("VELA_BLOCKED", self.ask.call_args.kwargs["system_prompt"])
        self.send("/persist off", "other")
        self.assertNotIn("VELA_BLOCKED", self.ask.call_args.kwargs["system_prompt"])
        for change in ("/new", "/model anthropic_api:b"):
            self.send("/persist on", change)
            self.assertFalse(self.s.persist_enabled)

    def test_persist_stops(self):
        for reply in ("", "Need approval", "VELA_CONTINUE\nMore text", "VELA_CONTINUE"):
            self.ask.reset_mock()
            self.ask.return_value = {"reply": reply}
            self.send("/persist investigate")
            self.ask.assert_called_once()
        self.ask.reset_mock()
        self.ask.return_value = {"reply":"Same result\nVELA_CONTINUE"}
        self.send("/persist investigate")
        self.assertEqual(self.ask.call_count, 2)

    def test_persist_limit_and_failures(self):
        self.ask.side_effect = [{"reply":f"Step {n}\nVELA_CONTINUE"} for n in range(6)]
        self.send("/persist investigate")
        self.assertEqual(self.ask.call_count, 6)
        self.assertIn("limit", "\n".join(self.log))
        for failure in (KeyboardInterrupt(), RuntimeError("offline")):
            self.ask.reset_mock()
            self.ask.side_effect = [{"reply":"Progress\nVELA_CONTINUE"}, failure]
            self.send("/new", "/persist investigate")
            self.assertEqual(self.ask.call_count, 2)
            self.assertEqual(len(self.s.messages), 2)

    def test_persist_does_not_repeat_review(self):
        self.ask.return_value = {"reply":"One step\nVELA_CONTINUE"}
        self.send("/persist on", "/mode edit", "/review tests", "/retry")
        self.assertEqual(self.ask.call_count, 2)
        for call in self.ask.call_args_list:
            self.assertEqual(call.kwargs["sandbox"], "read-only")

    def test_switch(self):
        self.send("/favorite fast", "private", "/model google_oauth:b", "new")
        self.assertEqual(len(self.ask.call_args.args[1]), 1)
        self.send("/use fast")
        self.assertEqual(self.s.model,"openai_api:a")
        self.assertEqual(self.s.messages, [])

    def test_save(self):
        self.send("one")
        self.assertFalse(self.s.data_dir.exists())
        self.send("/save draft", "two", "/save draft", "/new", "/resume draft")
        self.assertEqual(len(self.s.messages),2)
        self.send("/export draft", "/save ../escape")
        self.assertFalse((self.s.data_dir/"escape.json").exists())
        self.assertIn("one",(self.s.data_dir/"exports/draft.md").read_text())
        (self.root/"other dir").mkdir()
        self.send('/cwd "other dir"', "/resume draft")
        self.assertFalse(self.s.messages)

    def test_resume_errors(self):
        self.send("one","/save good","/model anthropic_api:b","two","/resume good")
        self.assertEqual(self.s.messages[0]["content"],"two")
        (self.s.data_dir/"sessions/bad.json").write_text("[]")
        self.send("/resume bad","/resume missing")
        self.assertEqual(self.s.messages[0]["content"],"two")

    def test_context(self):
        self.send("one","two","/trim 1","/context","/history")
        self.assertEqual(self.s.messages[0]["content"],"two")
        self.send("/undo")
        self.assertEqual(self.s.messages,[])
        self.assertEqual(self.s.session_tokens,10)

    def test_retry_and_modes(self):
        self.send("/mode edit","/plan build", "/retry", "/review changes")
        self.assertTrue(all(c.kwargs["sandbox"]=="read-only" for c in self.ask.call_args_list))
        self.assertEqual(len(self.s.messages),4)
        self.assertEqual(self.s.sandbox,"workspace-write")
        before=self.s.messages.copy()
        self.ask.side_effect=RuntimeError("failed")
        self.send("/retry")
        self.assertEqual(self.s.messages,before)

    def test_codex(self):
        self.send("/model chatgpt_oauth:c")
        self.s.codex_session = client = Mock()
        self.send("one","/undo")
        client.reset_thread.assert_called()
        self.send("/model openai_api:b")
        client.close.assert_called()

    def test_multiline_and_cancel(self):
        self.s.input_fn = Mock(side_effect=["first","/clear","/send","scratch","/cancel"])
        self.send("/paste","/paste")
        self.ask.assert_called_once()
        self.assertEqual(self.s.messages[0]["content"], "first\n/clear")

    def test_diff_stays_local(self):
        with patch("vela_commands.subprocess.run",return_value=Mock(stdout="diff", returncode=0)) as run:
            self.send("/diff staged", "/diff --help")
            self.assertEqual(run.call_count,1)
            self.assertIn("--cached", run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["cwd"], self.root)
            self.ask.assert_not_called()

    def test_invalid_models(self):
        self.send("/model invalid:xyz", "/model two words", "/model openai_api:")
        self.assertEqual(self.s.model,"openai_api:a")
        self.send("/model vendor/model")
        self.assertEqual(self.s.model,"openrouter:vendor/model")

    def test_modified_snapshot(self):
        self.send("first","/save snapshot","second")
        path=self.s.data_dir/"sessions/snapshot.json"
        path.write_text(path.read_text().replace('"user"', '"system"'))
        self.send("/resume snapshot")
        self.assertEqual(len(self.s.messages),4)
