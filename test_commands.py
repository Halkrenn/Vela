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
        self.send("/", "/hlep", "/help resume", "/clear oops", "/mode nope", "/persist status", "/permissions", "/doctor")
        self.ask.assert_not_called()
        joined = "\n".join(self.log)
        self.assertIn("/resume", joined)
        self.assertIn("Unknown", joined)
        self.assertIn("bash:", joined)

    def test_doctor_reports_bash_fallback_when_absent(self):
        with patch("providers.find_bash_bin", return_value=None), \
             patch("providers._is_windows", return_value=True):
            self.send("/doctor")
        self.assertIn("bash: not found (fallback: powershell.exe)", "\n".join(self.log))

    def test_plan_and_review_keep_prefixes_without_sandbox_modes(self):
        from vela_commands import PREFIXES

        self.send("/plan build", "/review tests")
        self.assertEqual(self.ask.call_count, 2)
        self.assertTrue(self.ask.call_args_list[0].args[1][0]["content"].endswith(PREFIXES["plan"] + "build"))
        self.assertTrue(self.ask.call_args_list[1].args[1][-1]["content"].endswith(PREFIXES["review"] + "tests"))
        for call in self.ask.call_args_list:
            self.assertNotIn("sandbox", call.kwargs)

    def test_switch(self):
        self.send("/favorite fast", "private", "/model google_oauth:b", "new")
        self.assertEqual(len(self.ask.call_args.args[1]), 1)
        self.send("/use fast")
        self.assertEqual(self.s.model,"openai_api:a")
        self.assertEqual(self.s.messages, [])

    def test_save(self):
        self.assertFalse(self.s.data_dir.exists())
        self.send("one")
        self.assertFalse((self.s.data_dir / "sessions").exists())
        self.assertTrue(self.s.transcript_path.exists())
        self.send("/save draft", "two", "/save draft", "/new")
        self.assertFalse(self.s.transcript_path.exists())
        self.send("/resume draft")
        self.assertEqual(len(self.s.messages),2)
        self.assertTrue(self.s.transcript_path.exists())
        self.send("/export draft", "/save ../escape")
        self.assertFalse((self.s.data_dir/"escape.json").exists())
        self.assertIn("one",(self.s.data_dir/"exports/draft.md").read_text())
        (self.root/"other dir").mkdir()
        self.send('/cwd "other dir"', "/resume draft")
        self.assertFalse(self.s.messages)
        self.assertFalse(self.s.transcript_path.exists())

    def test_resume_errors(self):
        from vela import strip_turn_prefixes

        self.send("one","/save good","/model anthropic_api:b","two","/resume good")
        self.assertEqual(strip_turn_prefixes(self.s.messages[0]["content"]),"two")
        (self.s.data_dir/"sessions/bad.json").write_text("[]")
        self.send("/resume bad","/resume missing")
        self.assertEqual(strip_turn_prefixes(self.s.messages[0]["content"]),"two")

    def test_context(self):
        from vela import strip_turn_prefixes

        self.send("one","two","/trim 1","/context","/history")
        self.assertEqual(strip_turn_prefixes(self.s.messages[0]["content"]),"two")
        self.assertIn("Tools: bash (yolo)", "\n".join(self.log))
        self.send("/undo")
        self.assertEqual(self.s.messages,[])
        self.assertFalse(self.s.transcript_path.exists())
        self.assertEqual(self.s.session_tokens,10)

    def test_retry_restores_history_on_failure(self):
        self.send("/plan build", "/retry", "/review changes")
        self.assertTrue(all("sandbox" not in c.kwargs for c in self.ask.call_args_list))
        self.assertEqual(len(self.s.messages),4)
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
        from vela import strip_turn_prefixes

        self.s.input_fn = Mock(side_effect=["first","/clear","/send","scratch","/cancel"])
        self.send("/paste","/paste")
        self.ask.assert_called_once()
        self.assertEqual(strip_turn_prefixes(self.s.messages[0]["content"]), "first\n/clear")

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

    def test_resume_odd_and_non_alternating_snapshot_and_empty_guard(self):
        import json

        sessions_dir = self.s.data_dir / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        odd_msgs = [
            {"role": "assistant", "content": "summary"},
            {"role": "user", "content": "q1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "q3"},
        ]
        (sessions_dir / "odd.json").write_text(
            json.dumps({"model": self.s.model, "cwd": str(self.root), "messages": odd_msgs}),
            encoding="utf-8",
        )
        self.send("/resume odd")
        self.assertEqual(self.s.messages, odd_msgs)
        self.assertTrue(self.s.transcript_path.exists())

        (sessions_dir / "empty.json").write_text(
            json.dumps({"model": self.s.model, "cwd": str(self.root), "messages": []}),
            encoding="utf-8",
        )
        self.send("/resume empty")
        self.assertEqual(self.s.messages, [])
        self.assertFalse(self.s.transcript_path.exists())

    def test_undo_and_retry_handle_non_pair_lengths(self):
        self.s.messages = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "assistant", "content": "a2"},
        ]
        self.send("/undo")
        self.assertEqual(self.s.messages, [])

        self.s.messages = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ]
        self.send("/undo")
        self.assertEqual(self.s.messages, [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}])

        from vela import strip_turn_prefixes

        self.s.messages = [
            {"role": "assistant", "content": "a0"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "assistant", "content": "a2"},
        ]
        self.send("/retry")
        self.assertEqual(strip_turn_prefixes(self.ask.call_args.args[1][-1]["content"]), "u1")
        self.assertEqual(len(self.s.messages), 3)
        self.assertEqual(self.s.messages[0], {"role": "assistant", "content": "a0"})
        self.assertEqual(self.s.messages[1]["role"], "user")
        self.assertEqual(strip_turn_prefixes(self.s.messages[1]["content"]), "u1")
        self.assertEqual(self.s.messages[2], {"role": "assistant", "content": "ok"})

        self.ask.reset_mock()
        self.s.messages = [{"role": "assistant", "content": "only-asst"}]
        self.send("/retry")
        self.ask.assert_not_called()
        self.assertEqual(self.s.messages, [{"role": "assistant", "content": "only-asst"}])
