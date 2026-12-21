import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import providers


class BashToolExecutionTests(unittest.TestCase):
    def test_clamp_bash_timeout_handles_invalid_and_extreme_values(self) -> None:
        self.assertEqual(providers._clamp_bash_timeout(None), 120)
        self.assertEqual(providers._clamp_bash_timeout("abc"), 120)
        self.assertEqual(providers._clamp_bash_timeout(0), 1)
        self.assertEqual(providers._clamp_bash_timeout(-50), 1)
        self.assertEqual(providers._clamp_bash_timeout(9999999), 86400)
        self.assertEqual(providers._clamp_bash_timeout("45"), 45)

    def test_run_bash_tool_executes_in_cwd_emits_event_and_reports_exit_code(self) -> None:
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hello.txt").write_text("vela-freehand", encoding="utf-8")
            out = providers._run_bash_tool("cat hello.txt", root, timeout_seconds=10, on_event=events.append)
        self.assertIn("vela-freehand", out)
        self.assertIn("[exit_code: 0]", out)
        self.assertEqual(events, [{"type": "tool_start", "command": "cat hello.txt"}])

    def test_run_bash_tool_handles_timeout_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.communicate.side_effect = [subprocess.TimeoutExpired(cmd="sleep", timeout=2), ("", "")]
            out = providers._run_bash_tool("sleep 10", Path(tmp), timeout_seconds=2)
            proc.kill.assert_called_once()
        self.assertIn("[timed out after 2s]", out)

    def test_run_bash_tool_truncates_large_output_preserving_head_and_tail(self) -> None:
        big = "HEAD_MARKER_" + ("x" * 40_000) + "_TAIL_MARKER"
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.communicate.return_value = (big, "")
            proc.returncode = 0
            out = providers._run_bash_tool("big", Path(tmp))
        self.assertIn("HEAD_MARKER_", out)
        self.assertIn("_TAIL_MARKER", out)
        self.assertIn("truncated", out)
        self.assertLessEqual(len(out), providers.BASH_MAX_OUTPUT_CHARS + 200)

    def test_find_bash_bin_probes_windows_candidate_and_caches_failure(self) -> None:
        fake_bash = r"C:\Fake\Git\bin\bash.exe"
        with mock.patch("providers.os.name", "nt"), \
             mock.patch("providers._find_cli_bin", return_value=fake_bash), \
             mock.patch("providers._bash_probe_cache", {}), \
             mock.patch("providers.subprocess.run", side_effect=OSError("blocked")) as m_run:
            self.assertIsNone(providers.find_bash_bin())
            self.assertIsNone(providers.find_bash_bin())
            m_run.assert_called_once()

    def test_run_bash_tool_falls_back_to_powershell_when_bash_unavailable_on_windows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers.find_bash_bin", return_value=None), \
             mock.patch("providers.os.name", "nt"), \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.communicate.return_value = ("ok", "")
            proc.returncode = 0
            out = providers._run_bash_tool("Write-Output ok", Path(tmp))
        cmd = m_popen.call_args.args[0]
        self.assertEqual(cmd, ["powershell.exe", "-NoProfile", "-Command", "Write-Output ok"])
        self.assertIn("ok", out)
        self.assertIn("[exit_code: 0]", out)
