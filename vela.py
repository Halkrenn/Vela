from __future__ import annotations
import argparse
import getpass
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

CLI_DIR = Path(__file__).resolve().parent
DEFAULT_ENV_PATH = CLI_DIR / ".env"
DEFAULT_STATE_PATH = CLI_DIR / ".vela_state.json"

if str(CLI_DIR) not in sys.path:
    sys.path.insert(0, str(CLI_DIR))

import providers  # noqa: E402
from vela_commands import Commands  # noqa: E402

PRIMARY_PROVIDER_LABELS = {
    "openrouter": "OpenRouter",
    "chatgpt_oauth": "ChatGPT OAuth",
    "google_oauth": "Google Gemini OAuth",
}


def build_freehand_prompt(cwd: Path, transcript_path: Path) -> str:
    """Build the minimal Freehand + Pi system prompt with workspace and transcript context."""
    return (
        f"You are working inside Vela CLI with full shell access in `{cwd}` on "
        f"OS: {platform.system()} ({sys.platform}) via `bash` (or your provider's native shell tool).\n"
        f"Your live conversation transcript is stored at `{transcript_path}` as a JSON list of "
        '{"role": "user"|"assistant", "content": "..."} objects. You may read, rewrite, trim, '
        "or summarize it at any time to manage your context window; Vela validates and reloads "
        "valid edits before the next round or turn.\n\n"
        "On `bash` calls, pass `timeout_seconds` (1 to 86400, default 120) when a command needs "
        "a custom limit. Be concise, inspect before guessing, and verify changes when appropriate. "
        "Never claim you inspected a file or ran a command unless you did. Invalid transcript edits "
        "are ignored so history stays intact. Nothing else is decided for you."
    )


def format_runtime_meter(
    *,
    turn: int,
    context_chars: int,
    last_tokens: int | None,
    last_in: int | None,
    last_out: int | None,
    session_tokens: int,
    session_usd: float,
    last_elapsed_s: float,
) -> str:
    """Format a compact runtime telemetry line for the model context."""
    parts = [f"turn={turn}", f"context_chars={context_chars:,}"]
    if last_tokens is not None:
        if last_in is not None and last_out is not None:
            parts.append(f"last={int(last_tokens):,} tok ({int(last_in):,} in / {int(last_out):,} out)")
        else:
            parts.append(f"last={int(last_tokens):,} tok")
    if session_tokens:
        parts.append(f"session={int(session_tokens):,} tok")
    if session_usd:
        parts.append(f"cost=${session_usd:.4f}")
    parts.append(f"elapsed={last_elapsed_s:.1f}s")
    return "[runtime: " + " | ".join(parts) + "]"


def _enable_windows_ansi() -> bool:
    """Enable Virtual Terminal ANSI escape sequences on Windows consoles when available."""
    if sys.platform != "win32":
        return os.environ.get("TERM") != "dumb"
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        pass
    return False


class LiveSpinner:
    """Single-line non-blocking activity indicator + 0.1s elapsed timer for interactive TTYs."""

    def __init__(self, enabled: bool = False, stream: Any = None) -> None:
        self.stream = stream or sys.stdout
        self.enabled = bool(enabled and getattr(self.stream, "isatty", lambda: False)())
        enc = (getattr(self.stream, "encoding", "") or "").lower()
        self._frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if "utf" in enc else "|/-\\"
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._paused = False
        self._status = "thinking"
        self._t0 = time.monotonic()
        self._thread: threading.Thread | None = None
        self._idx = 0
        self._visible = False

    def start(self, status: str = "thinking") -> None:
        self._t0 = time.monotonic()
        self._status = status
        if not self.enabled or self._thread is not None:
            return
        _enable_windows_ansi()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _clear_line_locked(self) -> None:
        if self.enabled and self._visible:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
            self._visible = False

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            with self._lock:
                if not self._paused:
                    frame = self._frames[self._idx % len(self._frames)]
                    self._idx += 1
                    elapsed = time.monotonic() - self._t0
                    self.stream.write(f"\r\x1b[2K  {frame} {self._status} ({elapsed:.1f}s)")
                    self.stream.flush()
                    self._visible = True
            self._stop_evt.wait(0.1)

    def update(self, status: str) -> None:
        with self._lock:
            self._status = status
            self._paused = False

    def pause_and_clear(self) -> None:
        with self._lock:
            self._paused = True
            self._clear_line_locked()

    def resume(self, status: str | None = None) -> None:
        with self._lock:
            if status:
                self._status = status
            self._paused = False

    def stop(self) -> None:
        if self._thread is None:
            with self._lock:
                self._clear_line_locked()
            return
        self._stop_evt.set()
        self._thread.join(timeout=0.5)
        self._thread = None
        with self._lock:
            self._clear_line_locked()


class VelaSession(Commands):
    """Interactive terminal chat session with streaming output & shared multi-provider auth."""

    def __init__(
        self,
        env_path: Path = DEFAULT_ENV_PATH,
        state_path: Path = DEFAULT_STATE_PATH,
        initial_model: str | None = None,
        cwd: Path | str | None = None,
        input_fn: Callable[[str], str] = input,
        secret_fn: Callable[[str], str] | None = None,
        out_fn: Callable[[str], None] = print,
        delta_fn: Callable[[str], None] | None = None,
        stream_tty: bool | None = None,
        data_dir: Path | None = None,
    ) -> None:
        self.env_path = Path(env_path)
        self.state_path = Path(state_path)
        self.data_dir = data_dir or Path.home() / '.vela-cli'
        self.transcript_path = self.data_dir / "runtime" / f"transcript-{os.getpid()}-{id(self)}.json"
        self.cwd = Path(cwd).resolve() if cwd else Path.cwd()
        self.input_fn = input_fn
        self.secret_fn = secret_fn or getpass.getpass
        self.out_fn = out_fn
        self.delta_fn = delta_fn or self._default_delta
        self.stream_tty = sys.stdout.isatty() if stream_tty is None else bool(stream_tty)
        self.messages: list[dict[str, str]] = []
        self.turn_count: int = 0
        self.session_tokens: int = 0
        self.session_usd: float = 0.0
        self.last_turn_stats: dict[str, Any] | None = None
        self.last_rate_limit_used_pct: int | None = None
        self.codex_session: providers.CodexAppServerSession | None = None

        self.statuses = providers.get_all_provider_statuses(self.env_path)
        try:
            self.model = self._canonical(self._resolve_initial_model(initial_model))
        except ValueError:
            self.model = ""
            self.out_fn("Invalid model. Select a model with /models.")

    @staticmethod
    def _default_delta(chunk: str) -> None:
        sys.stdout.write(chunk)
        sys.stdout.flush()

    def _read_transcript_text(self) -> str | None:
        try:
            return self.transcript_path.read_text(encoding="utf-8-sig") if self.transcript_path.exists() else None
        except (OSError, UnicodeDecodeError):
            return None

    def _sync_transcript(self) -> None:
        try:
            providers._atomic_write_text(
                self.transcript_path,
                json.dumps(self.messages, ensure_ascii=False, indent=2),
                dir_mode=0o700,
            )
        except OSError:
            pass

    def _remove_transcript(self) -> None:
        try:
            if self.transcript_path.exists():
                self.transcript_path.unlink()
        except OSError:
            pass
        try:
            self.transcript_path.parent.rmdir()
        except OSError:
            pass

    def close(self) -> None:
        """Clean up persistent provider sessions and runtime transcript cleanly."""
        if self.codex_session is not None:
            self.codex_session.close()
            self.codex_session = None
        self._remove_transcript()

    def _load_saved_model(self) -> str:
        if not self.state_path.exists():
            return ""
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return self._canonical(str(data.get("model") or "").strip())
        except Exception:
            return ""

    def _save_model(self, model_spec: str) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps({"model": model_spec}, indent=2), encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def _canonical(spec: str) -> str:
        if not spec:
            return ""
        provider, separator, slug = spec.strip().partition(":")
        if not separator:
            provider, slug = "openrouter", provider
        if provider not in {"google_oauth", "chatgpt_oauth", "openrouter", "openai_api",
                            "anthropic_api", "gemini_api"} or not slug or any(c.isspace() for c in spec):
            raise ValueError("Use /models to select a provider:slug.")
        return provider + ":" + slug

    def _set_model(self, model_spec: str) -> None:
        selected = self._canonical(model_spec)
        if selected != self.model:
            self._switch_context()
        self.model = selected
        if self.model:
            self._save_model(self.model)

    def _is_model_provider_authed(self, model_spec: str, statuses_by_id: dict[str, dict[str, Any]]) -> bool:
        if ":" in model_spec:
            pid = model_spec.split(":", 1)[0]
            return bool(statuses_by_id.get(pid, {}).get("authenticated"))
        return bool(statuses_by_id.get("openrouter", {}).get("authenticated"))

    def _pick_default_model_for_provider(self, provider_id: str) -> str:
        if provider_id == "openrouter":
            return "openrouter:openrouter/auto"
        try:
            discovered = providers.discover_all_models(self.env_path, force_refresh=True)
            for item in discovered.get("models") or []:
                if item.get("provider") == provider_id and item.get("id"):
                    return str(item["id"])
        except Exception:
            pass
        return ""

    def _resolve_initial_model(self, initial_model: str | None) -> str:
        if initial_model and initial_model.strip():
            return initial_model.strip()
        by_id = {s["id"]: s for s in self.statuses}
        saved = self._load_saved_model()
        if saved and self._is_model_provider_authed(saved, by_id):
            return saved
        if by_id.get("openrouter", {}).get("authenticated"):
            return "openrouter:openrouter/auto"
        for pid in ("chatgpt_oauth", "google_oauth", "openai_api", "gemini_api", "anthropic_api"):
            if by_id.get(pid, {}).get("authenticated"):
                picked = self._pick_default_model_for_provider(pid)
                if picked:
                    return picked
        return ""

    def _refresh_statuses(self) -> dict[str, dict[str, Any]]:
        self.statuses = providers.get_all_provider_statuses(self.env_path)
        return {s["id"]: s for s in self.statuses}

    def print_banner(self) -> None:
        by_id = {s["id"]: s for s in self.statuses}
        connected = [st.get("label", pid) for pid, st in by_id.items() if st.get("authenticated")]
        self.out_fn("Vela  |  Connected: " + (", ".join(connected) or "none"))
        if self.model:
            self.out_fn(f"Active model: {self.model}  |  Tools: bash (yolo)  |  Dir: {self.cwd}")
        else:
            self.out_fn("No active account connected yet. Run /login to sign into OpenRouter, ChatGPT, or Google Gemini.")
        self.out_fn("Type / for commands or /help <word> to search. Save before changing models or folders.")

    def _print_status(self) -> None:
        self._refresh_statuses()
        cost = f"  |  Session cost: ${self.session_usd:.4f}" if self.session_usd else ""
        self.out_fn(f"\nActive model: {self.model or '(none)'}")
        self.out_fn(f"Workspace: {self.cwd}  |  Tools: bash (yolo)  |  Session tokens: {self.session_tokens:,}{cost}")
        for st in self.statuses:
            state = "CONNECTED" if st.get("authenticated") else "not connected"
            self.out_fn(f"  - {st['label']}: {state} ({st.get('detail', '')})")
        self.out_fn("")

    def _after_login_success(self, provider_id: str) -> None:
        providers.invalidate_model_cache()
        self._refresh_statuses()
        if self.model.startswith(provider_id + ":"):
            self._switch_context()
        picked = self._pick_default_model_for_provider(provider_id)
        if picked:
            self._set_model(picked)
            self.out_fn(f"Connected {provider_id}. Active model: {self.model}")
        else:
            self.out_fn(f"Connected {provider_id}.")

    def _handle_login(self, arg: str) -> None:
        choice = arg.strip().lower()
        if not choice:
            self.out_fn(
                "\nSign in with:\n"
                "  1) OpenRouter (Browser OAuth)\n"
                "  2) OpenRouter (Paste API Key)\n"
                "  3) ChatGPT Account (OAuth via Codex)\n"
                "  4) Google Gemini Account (OAuth via AGY)\n"
                "  0) Cancel"
            )
            sel = self.input_fn("Select [0-4]: ").strip()
            mapping = {"1": "openrouter", "2": "openrouter-key", "3": "chatgpt", "4": "google", "0": "", "": ""}
            if sel not in mapping:
                self.out_fn("Invalid selection.")
                return
            choice = mapping[sel]
            if not choice:
                return

        if choice in ("openrouter", "or"):
            self.out_fn("Opening OpenRouter OAuth in your browser...")
            try:
                providers.login_openrouter_pkce(
                    self.env_path,
                    timeout_s=120.0,
                    open_browser=True,
                    on_url=lambda u: self.out_fn(f"If your browser did not open, visit:\n  {u}"),
                )
            except Exception as exc:
                self.out_fn(f"[error] OpenRouter OAuth failed: {exc}")
                return
            self._after_login_success("openrouter")
            return

        if choice in ("openrouter-key", "key"):
            key = self.secret_fn("Paste OPENROUTER_API_KEY: ").strip()
            if not key:
                self.out_fn("Cancelled (empty key).")
                return
            providers.write_env_keys(self.env_path, {"OPENROUTER_API_KEY": key})
            providers.invalidate_model_cache()
            self._after_login_success("openrouter")
            return

        if choice in ("chatgpt", "chatgpt_oauth", "codex", "openai"):
            try:
                rc = providers.run_interactive_cli_login("chatgpt_oauth")
            except Exception as exc:
                self.out_fn(f"[error] ChatGPT OAuth failed: {exc}")
                return
            if rc != 0:
                self.out_fn(f"[error] Codex login exited with code {rc}.")
                return
            self._after_login_success("chatgpt_oauth")
            return

        if choice in ("google", "google_oauth", "gemini", "agy"):
            try:
                rc = providers.run_interactive_cli_login("google_oauth")
            except Exception as exc:
                self.out_fn(f"[error] Google Gemini OAuth failed: {exc}")
                return
            if rc != 0:
                self.out_fn(f"[error] AGY login exited with code {rc}.")
                return
            self._after_login_success("google_oauth")
            return

        self.out_fn(f"Unknown login target: {choice}. Use openrouter, openrouter-key, chatgpt, or google.")

    def _handle_logout(self, arg: str) -> None:
        aliases = {
            "openrouter": "openrouter",
            "or": "openrouter",
            "chatgpt": "chatgpt_oauth",
            "chatgpt_oauth": "chatgpt_oauth",
            "codex": "chatgpt_oauth",
            "google": "google_oauth",
            "google_oauth": "google_oauth",
            "gemini": "google_oauth",
            "agy": "google_oauth",
        }
        target = aliases.get(arg.strip().lower(), "")
        if not target:
            by_id = self._refresh_statuses()
            connected = [pid for pid in ("openrouter", "chatgpt_oauth", "google_oauth") if by_id.get(pid, {}).get("authenticated")]
            if not connected:
                self.out_fn("No accounts are currently signed in.")
                return
            self.out_fn("\nSign out of:")
            for idx, pid in enumerate(connected, start=1):
                self.out_fn(f"  {idx}) {PRIMARY_PROVIDER_LABELS[pid]}")
            self.out_fn("  0) Cancel")
            sel = self.input_fn(f"Select [0-{len(connected)}]: ").strip()
            if not sel or sel == "0":
                return
            if not sel.isdigit() or not (1 <= int(sel) <= len(connected)):
                self.out_fn("Invalid selection.")
                return
            target = connected[int(sel) - 1]

        try:
            providers.logout_oauth(target, self.env_path)
        except Exception as exc:
            self.out_fn(f"[error] Sign out failed: {exc}")
            return
        self._refresh_statuses()
        if self.model.startswith(f"{target}:"):
            self._switch_context()
            self.model = self._canonical(self._resolve_initial_model(None))
        self.out_fn(f"Signed out of {PRIMARY_PROVIDER_LABELS.get(target, target)}. Active model: {self.model or '(none)'}")

    def _handle_models(self, query: str) -> None:
        self.out_fn("Discovering models across connected accounts...")
        try:
            discovered = providers.discover_all_models(self.env_path, force_refresh=True)
        except Exception as exc:
            self.out_fn(f"[error] Model discovery failed: {exc}")
            return

        models = discovered.get("models") or []
        q = query.strip().lower()
        if q:
            models = [
                m
                for m in models
                if q in str(m.get("id", "")).lower()
                or q in str(m.get("name", "")).lower()
                or q in str(m.get("slug", "")).lower()
                or q in str(m.get("provider", "")).lower()
            ]

        if not models:
            self.out_fn("No matching models found. Run /login to connect an account or broaden your filter.")
            return

        limit = 60 if q else 30
        shown = models[:limit]
        self.out_fn("")
        for idx, m in enumerate(shown, start=1):
            marker = "*" if m.get("id") == self.model else " "
            self.out_fn(f" {marker} {idx:2d}) {m.get('id')}  [{m.get('name', m.get('slug', ''))}]")
        if len(models) > limit:
            self.out_fn(f"... showing {limit} of {len(models)} models. Use '/models <filter>' to narrow.")

        choice = self.input_fn("Select model # (or Enter to cancel): ").strip()
        if not choice:
            return
        if not choice.isdigit() or not (1 <= int(choice) <= len(shown)):
            self.out_fn("Invalid selection.")
            return
        self._set_model(str(shown[int(choice) - 1]["id"]))
        self.out_fn(f"Switched model to: {self.model}")

    def _chat(self, line: str) -> bool:
        if not self.model:
            self.out_fn("No active model/account connected. Run /login first.")
            return True
        self._turn(line)
        return True

    def _turn(self, line: str) -> str | None:
        start = len(self.messages)
        self.messages.append({"role": "user", "content": line})
        base_prompt = build_freehand_prompt(self.cwd, self.transcript_path)
        meter = ""
        if self.last_turn_stats is not None:
            meter = format_runtime_meter(
                turn=self.turn_count + 1,
                context_chars=sum(len(m["content"]) for m in self.messages),
                last_tokens=self.last_turn_stats.get("tokens"),
                last_in=self.last_turn_stats.get("input_tokens"),
                last_out=self.last_turn_stats.get("output_tokens"),
                session_tokens=self.session_tokens,
                session_usd=self.session_usd,
                last_elapsed_s=float(self.last_turn_stats.get("elapsed_s") or 0.0),
            )
        is_codex = self.model.startswith("chatgpt_oauth:")
        messages_to_send = list(self.messages)
        if is_codex:
            instructions = base_prompt
            if meter:
                messages_to_send[-1] = {"role": "user", "content": f"{meter}\n\n{line}"}
        else:
            instructions = f"{base_prompt}\n\n{meter}" if meter else base_prompt

        self._sync_transcript()
        raw_before = self._read_transcript_text()

        spinner = LiveSpinner(enabled=self.stream_tty, stream=getattr(self, "spinner_stream", None))
        header_printed = False
        turn_tokens: int | None = None
        turn_in: int | None = None
        turn_out: int | None = None
        turn_rl: int | None = None
        need_leading_newline_after_tool = False

        if is_codex and self.codex_session is None:
            self.codex_session = providers.CodexAppServerSession(cwd=self.cwd)

        def _on_event(evt: dict[str, Any]) -> None:
            nonlocal header_printed, turn_tokens, turn_in, turn_out, turn_rl, need_leading_newline_after_tool
            etype = evt.get("type")
            if etype == "status":
                if not header_printed:
                    spinner.update(str(evt.get("text") or "working"))
            elif etype == "tool_start":
                spinner.pause_and_clear()
                if header_printed:
                    self.delta_fn("\n")
                    need_leading_newline_after_tool = True
                self.out_fn(f"  ↳ $ {evt.get('command', '')}")
                if not header_printed:
                    spinner.resume("running tool")
            elif etype == "delta":
                delta = str(evt.get("text") or "")
                if not delta:
                    return
                spinner.stop()
                if not header_printed:
                    self.delta_fn(f"\nassistant ({self.model})> ")
                    header_printed = True
                elif need_leading_newline_after_tool:
                    self.delta_fn("\n")
                    need_leading_newline_after_tool = False
                self.delta_fn(delta)
            elif etype == "usage":
                if evt.get("total_tokens") is not None:
                    turn_tokens = int(evt["total_tokens"])
                if evt.get("input_tokens") is not None:
                    turn_in = int(evt["input_tokens"])
                if evt.get("output_tokens") is not None:
                    turn_out = int(evt["output_tokens"])
            elif etype == "rate_limit":
                if evt.get("used_percent") is not None:
                    turn_rl = int(evt["used_percent"])

        spinner.start("thinking")
        try:
            res = providers.stream_model_messages(
                self.model,
                messages_to_send,
                self.env_path,
                system_prompt=instructions,
                cwd=self.cwd,
                on_event=_on_event,
                codex_session=self.codex_session,
                timeout_s=600.0,
                transcript_path=self.transcript_path,
            )
            spinner.stop()
            reply = str(res.get("reply") or "")
            if not header_printed and reply:
                self.delta_fn(f"\nassistant ({res.get('model', self.model)})> {reply}")
                header_printed = True
            if header_printed:
                self.delta_fn("\n")

            edited = res.get("transcript_messages")
            if edited is None:
                raw_after = self._read_transcript_text()
                if raw_after is not None and raw_after != raw_before:
                    edited = providers.parse_valid_transcript(raw_after)
            if isinstance(edited, list) and edited:
                self.messages = [dict(m) for m in edited]
                if self.codex_session:
                    self.codex_session.reset_thread()

            self.messages.append({"role": "assistant", "content": reply})
            self._sync_transcript()

            final_in = res.get("input_tokens") if res.get("input_tokens") is not None else turn_in
            final_out = res.get("output_tokens") if res.get("output_tokens") is not None else turn_out
            final_tok = res.get("tokens") if res.get("tokens") is not None else turn_tokens
            if final_tok is None and ((final_in or 0) > 0 or (final_out or 0) > 0):
                final_tok = int(final_in or 0) + int(final_out or 0)
            if final_tok is None:
                final_in = None
                final_out = None
            if final_tok is not None:
                self.session_tokens += int(final_tok)
            if res.get("usd") is not None:
                self.session_usd += float(res["usd"])
            final_rl = res.get("rate_limit_used_pct") if res.get("rate_limit_used_pct") is not None else turn_rl
            if final_rl is not None:
                self.last_rate_limit_used_pct = int(final_rl)

            elapsed_s = float(res.get("elapsed_ms") or 0) / 1000.0
            self.turn_count += 1
            self.last_turn_stats = {
                "tokens": int(final_tok) if final_tok is not None else None,
                "input_tokens": int(final_in) if final_in is not None else None,
                "output_tokens": int(final_out) if final_out is not None else None,
                "elapsed_s": elapsed_s,
            }

            meter_parts = [f"{elapsed_s:.1f}s"]
            if final_tok is not None:
                if final_in is not None and final_out is not None:
                    meter_parts.append(f"{int(final_tok):,} tok ({int(final_in):,} in / {int(final_out):,} out)")
                else:
                    meter_parts.append(f"{int(final_tok):,} tok")
            if self.session_tokens:
                meter_parts.append(f"session: {self.session_tokens:,} tok")
            if self.session_usd:
                meter_parts.append(f"${self.session_usd:.4f}")
            if self.last_rate_limit_used_pct is not None:
                meter_parts.append(f"{max(0, 100 - self.last_rate_limit_used_pct)}% quota left")

            finish_reason = str(res.get("finish_reason") or "").strip()
            warning = str(res.get("warning") or "").strip()
            normal_reasons = {"", "stop", "end_turn", "completed", "complete"}
            abnormal_finish = bool(finish_reason) and finish_reason.lower() not in normal_reasons
            if not reply:
                details = [p for p in (f"reason: {finish_reason}" if finish_reason else "", warning) if p]
                suffix = f" ({'; '.join(details)})" if details else " — try /retry."
                self.out_fn(f"[warning] Model returned no response text{suffix}")
            elif abnormal_finish or warning:
                details = [p for p in (f"reason: {finish_reason}" if abnormal_finish else "", warning) if p]
                self.out_fn(f"[warning] Response stopped early ({'; '.join(details)}).")

            self.out_fn("[" + " • ".join(meter_parts) + "]\n")
            return reply
        except KeyboardInterrupt:
            spinner.stop()
            del self.messages[start:]
            if self.messages:
                self._sync_transcript()
            else:
                self._remove_transcript()
            if self.codex_session:
                self.codex_session.reset_thread()
            if header_printed:
                self.delta_fn("\n")
            self.out_fn("[interrupted]\n")
        except Exception as exc:
            spinner.stop()
            del self.messages[start:]
            if self.messages:
                self._sync_transcript()
            else:
                self._remove_transcript()
            if self.codex_session:
                self.codex_session.reset_thread()
            if header_printed:
                self.delta_fn("\n")
            self.out_fn(f"[error] {exc}\n")
        return None

    def run(self) -> None:
        try:
            if (self.input_fn is input and self.out_fn is print and self.stream_tty
                    and sys.stdin.isatty() and _enable_windows_ansi()
                    and sys.stdout.encoding.lower().replace("-", "") == "utf8"):
                from vela_terminal import Terminal
                Terminal(self).run()
                return
            self.print_banner()
            while True:
                try:
                    user_in = self.input_fn(f"[{self.cwd.name or self.cwd} | {self.model or 'no model'} | yolo] > ")
                except (EOFError, KeyboardInterrupt):
                    self.out_fn("\nExiting.")
                    break
                if not self.handle_line(user_in):
                    break
        finally:
            self.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="vela", description="Vela CLI")
    parser.add_argument("--commands", action="store_true", help="List commands offline and exit")
    parser.add_argument("--model", default=None, help="Initial model spec (<provider>:<slug> or OpenRouter slug)")
    parser.add_argument("--env", default=str(DEFAULT_ENV_PATH), help="Path to Vela provider settings")
    parser.add_argument("--cwd", default=None, help="Initial workspace directory")
    args = parser.parse_args()
    if args.commands:
        Commands.print_commands()
        return

    if args.cwd and not Path(args.cwd).expanduser().is_dir():
        parser.error("--cwd must point to an existing directory")
    if args.model:
        try:
            args.model = VelaSession._canonical(args.model)
        except ValueError as exc:
            parser.error(str(exc))
    session = VelaSession(
        env_path=Path(args.env),
        initial_model=args.model,
        cwd=Path(args.cwd).expanduser() if args.cwd else None,
    )
    session.run()


if __name__ == "__main__":
    main()
