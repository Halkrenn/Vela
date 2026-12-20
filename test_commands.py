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
