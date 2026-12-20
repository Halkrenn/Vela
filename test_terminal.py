import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import providers
import vela_terminal as ui


class TerminalTests(unittest.TestCase):
    def test_compact_banner(self):
        for width in range(1, 81):
            rows = [ui.PLAIN.sub("", row) for row in ui.banner(width, 24)]
            self.assertEqual(len(rows), 3 if width >= 20 else 1)
            self.assertTrue(all(ui.cells(row) <= width for row in rows))
            self.assertFalse(any("⠀" <= c <= "⣿" or c in "░▒▓" for c in "".join(rows)))
            if width >= 4:
                self.assertIn("Vela", "".join(rows))

    def test_picker(self):
        e = ui.Editor()
        e.key("/")
        self.assertGreater(len(e.matches), 10)
        e.key("down")
        self.assertEqual(e.key("enter"), "/model")
        e = ui.Editor()
        for ch in "/pl":
            e.key(ch)
        self.assertEqual(e.matches, ["plan"])
        self.assertIsNone(e.key("enter"))
        self.assertEqual(e.text, "/plan ")
        self.assertFalse(e.matches)
        e.key("x")
        self.assertEqual(e.key("enter"), "/plan x")

    def test_literal_and_exact(self):
        for line in ("//plan", "/model", "/help search", "/cd", "/"):
            e = ui.Editor()
            for ch in line:
                e.key(ch)
            self.assertEqual(e.key("enter"), line)
        e = ui.Editor()
        e.key("/")
        e.key("up")
        self.assertEqual(e.selected, len(e.matches) - 1)
        e.key("escape")
        self.assertFalse(e.matches)

    def test_usage(self):
        quota = providers.parse_codex_rate_limits(
            {
                "rateLimits": {
                    "primary": {"usedPercent": 14, "windowDurationMins": 300},
                    "secondary": {"usedPercent": 46, "windowDurationMins": 10080},
                }
            }
        )
        label = ui.account_text("chatgpt_oauth", quota)
        self.assertIn("86%", label)
        self.assertIn("54%", label)
        self.assertIn("$0.00", ui.account_text("openrouter", {"remaining_usd": 0}))
        self.assertNotIn("$", ui.account_text("openrouter", None))
        self.assertFalse(providers.parse_codex_rate_limits({"rateLimits": {"primary": {}}})["buckets"])
        with (
            patch.object(providers, "_resolve_key", return_value="dummy"),
            patch.object(providers, "_http_json", return_value={"data": {}}),
        ):
            self.assertIsNone(providers._fetch_openrouter_usage(None))

    def test_footer(self):
        s = SimpleNamespace(
            model="openrouter:test",
            statuses=[{"id": "openrouter", "authenticated": True}],
            env_path=None,
            session_tokens=0,
            last_rate_limit_used_pct=None,
            sandbox="read-only",
            persist_enabled=False,
        )
        with (
            patch.object(
                providers, "_fetch_openrouter_usage", return_value={"remaining_usd": 12.34}
            ) as fetch,
            patch.object(providers, "_fetch_chatgpt_oauth_usage") as other,
        ):
            f = ui.Footer(s)
            f.refresh()
            f.worker.join(2)
            f.refresh()
            fetch.assert_called_once()
            other.assert_not_called()
            self.assertIn("$12.34", f.text())
            s.model = ""
            f.refresh()
            self.assertNotIn("$", f.text())

    def test_render_and_secret(self):
        s = SimpleNamespace(
            model="",
            statuses=[],
            session_tokens=0,
            persist_enabled=False,
            sandbox="read-only",
            last_rate_limit_used_pct=None,
        )
        t = ui.Terminal(s)
        t.editor = ui.Editor()
        t.editor.key("/")
        for w, h in [(90, 26), (32, 12), (15, 5)]:
            rows, cursor = t.frame(w, h)
            self.assertEqual(len(rows), h)
            self.assertIn("/login", rows[-1])
            self.assertTrue(all(ui.cells(ui.PLAIN.sub("", line)) <= w for line in rows))
            self.assertLessEqual(cursor, w)
        t.draw = Mock()
        with patch.object(ui, "keys", return_value=(k for k in [*"hidden", "enter"])):
            self.assertEqual(t.read("Key: ", secret=True), "hidden")
        self.assertNotIn("hidden", str(t.lines))

    def test_delayed_balance_cannot_cross_accounts(self):
        import threading

        gate = threading.Event()
        s = SimpleNamespace(
            model="openrouter:test",
            statuses=[{"id": p, "authenticated": True} for p in ("openrouter", "chatgpt_oauth")],
            env_path=None,
            session_tokens=0,
            last_rate_limit_used_pct=None,
            sandbox="read-only",
            persist_enabled=False,
        )

        def delayed(_):
            gate.wait(2)
            return {"remaining_usd": 99}

        with (
            patch.object(providers, "_fetch_openrouter_usage", delayed),
            patch.object(providers, "_fetch_chatgpt_oauth_usage", side_effect=TimeoutError),
        ):
            f = ui.Footer(s)
            f.refresh()
            first = f.worker
            s.model = "chatgpt_oauth:demo"
            s.last_rate_limit_used_pct = 14
            f.refresh()
            gate.set()
            first.join(2)
            f.worker.join(2)
            self.assertIsNone(f.data)
            self.assertIn("86%", f.text())

    def test_stream_and_picker(self):
        import io

        import vela

        events = [list("hello") + ["enter"], ["/", "up", "enter"]]
        with (
            patch.object(providers, "get_all_provider_statuses", return_value=[]),
            patch.object(
                providers, "stream_model_messages", return_value={"reply": "Hello there", "tokens": 12}
            ),
            patch.object(ui, "keys", side_effect=lambda: (k for k in events.pop(0))),
            patch.object(ui.sys, "stdout", new_callable=io.StringIO) as output,
        ):
            s = vela.VelaSession(initial_model="openai_api:demo", stream_tty=True)
            ui.Terminal(s).run()
            rendered = output.getvalue()
            self.assertIn("Hello there", rendered)
            self.assertIn("/exit", rendered)
            self.assertTrue(rendered.endswith("?1049l"))
