from __future__ import annotations
import argparse
import copy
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
from vela_commands import Commands, count_user_turns, message_text_size, strip_turn_prefixes  # noqa: E402

PRIMARY_PROVIDER_LABELS = {
    "openrouter": "OpenRouter",
    "chatgpt_oauth": "ChatGPT OAuth",
    "google_oauth": "Google Gemini OAuth",
    "openai_compat": "OpenAI-Compatible API",
}


def build_runtime_prompt(cwd: Path | None = None, transcript_path: Path | None = None) -> str:
    """Return the static, cache-friendly minimal Vela runtime prompt."""
    _ = (cwd, transcript_path)
    return (
        "You are working inside Vela CLI with full shell access via `bash` (or your provider's "
        "native shell tool).\n"
        "The workspace directory is available in `VELA_CWD` (`$VELA_CWD` in bash / "
        "`$env:VELA_CWD` in PowerShell) and matches your shell's working directory.\n"
        "Your live conversation transcript is stored at `VELA_TRANSCRIPT` (`$VELA_TRANSCRIPT` in "
        'bash / `$env:VELA_TRANSCRIPT` in PowerShell) as a JSON list of '
        '{"role": "user"|"assistant"|"tool", "content": "..."} entries (including tool calls '
        "and outputs). You may read, rewrite, trim, or summarize it at any time to manage your "
        "context window; Vela validates and reloads valid edits before the next round or turn.\n\n"
        "On `bash` calls, pass `timeout_seconds` (1 to 86400, default 120) when a command needs "
        "a custom limit. Be concise, inspect before guessing, and verify changes when appropriate. "
        "Never claim you inspected a file or ran a command unless you did. Invalid transcript edits "
        "are ignored so history stays intact. Nothing else is decided for you."
    )


def format_session_header(cwd: Path, transcript_path: Path) -> str:
    """Format the one-time session metadata prefix persisted on the first user turn."""
    return f"[session: cwd={cwd} | os={platform.system()} ({sys.platform}) | transcript={transcript_path}]"


def format_runtime_meter(
    *,
    turn: int,
    context_chars: int,
    last_tokens: int | None,
    last_in: int | None,
    last_out: int | None,
    last_cached: int | None = None,
    session_tokens: int,
    session_usd: float,
    last_elapsed_s: float,
) -> str:
    """Format a compact runtime telemetry line for the model context."""
    parts = [f"turn={turn}", f"context_chars={context_chars:,}"]
    if last_tokens is not None:
        if last_in is not None and last_out is not None:
            if last_cached is not None and last_cached > 0:
                parts.append(
                    f"last={int(last_tokens):,} tok ({int(last_in):,} in [{int(last_cached):,} cached] / {int(last_out):,} out)"
                )
            else:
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
        timeout_s: float = 0.0,
        max_rounds: int = 0,
        skip_status_check: bool = False,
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
        self.timeout_s: float = float(timeout_s)
        self.max_rounds: int = int(max_rounds)
        self.messages: list[dict[str, Any]] = []
        self.pending_images: list[dict[str, str]] = []
        self.turn_count: int = 0
        self.session_tokens: int = 0
        self.session_cached_tokens: int = 0
        self.session_usd: float = 0.0
        self.last_turn_stats: dict[str, Any] | None = None
        self.last_rate_limit_used_pct: int | None = None
        self.codex_session: providers.CodexAppServerSession | None = None

        self.statuses = [] if (skip_status_check and initial_model and initial_model.strip()) else providers.get_all_provider_statuses(self.env_path)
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
                            "anthropic_api", "gemini_api", "openai_compat"} or not slug or any(c.isspace() for c in spec):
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
        for pid in ("chatgpt_oauth", "google_oauth", "openai_api", "gemini_api", "anthropic_api", "openai_compat"):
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
        elif provider_id == "openai_compat":
            self.out_fn(
                "Connected openai_compat. No models were auto-discovered; "
                "run /model openai_compat:<slug> to select a model."
            )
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
                "  5) OpenAI-Compatible API (Ollama, vLLM, DeepSeek, etc.)\n"
                "  0) Cancel"
            )
            sel = self.input_fn("Select [0-5]: ").strip()
            mapping = {
                "1": "openrouter",
                "2": "openrouter-key",
                "3": "chatgpt",
                "4": "google",
                "5": "compat",
                "0": "",
                "": "",
            }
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

        if choice in ("compat", "openai_compat", "openai-compat"):
            base_url = self.input_fn("OPENAI_COMPAT_BASE_URL (e.g. http://localhost:11434/v1): ").strip()
            if not base_url:
                self.out_fn("Cancelled (empty base URL).")
                return
            key = self.secret_fn("OPENAI_COMPAT_API_KEY (optional, Enter to skip): ").strip()
            providers.write_env_keys(
                self.env_path,
                {
                    "OPENAI_COMPAT_BASE_URL": base_url,
                    "OPENAI_COMPAT_API_KEY": key if key else "__CLEAR__",
                },
            )
            providers.invalidate_model_cache()
            self._after_login_success("openai_compat")
            return

        self.out_fn(f"Unknown login target: {choice}. Use openrouter, openrouter-key, chatgpt, google, or compat.")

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
            "compat": "openai_compat",
            "openai_compat": "openai_compat",
            "openai-compat": "openai_compat",
        }
        target = aliases.get(arg.strip().lower(), "")
        if not target:
            by_id = self._refresh_statuses()
            connected = [
                pid
                for pid in ("openrouter", "chatgpt_oauth", "google_oauth", "openai_compat")
                if by_id.get(pid, {}).get("authenticated")
            ]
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
        prefix_parts: list[str] = []
        if not self.messages or self.last_turn_stats is None:
            prefix_parts.append(format_session_header(self.cwd, self.transcript_path))
        if self.last_turn_stats is not None:
            prefix_parts.append(
                format_runtime_meter(
                    turn=self.turn_count + 1,
                    context_chars=message_text_size(self.messages) + len(line),
                    last_tokens=self.last_turn_stats.get("tokens"),
                    last_in=self.last_turn_stats.get("input_tokens"),
                    last_out=self.last_turn_stats.get("output_tokens"),
                    last_cached=self.last_turn_stats.get("cached_tokens"),
                    session_tokens=self.session_tokens,
                    session_usd=self.session_usd,
                    last_elapsed_s=float(self.last_turn_stats.get("elapsed_s") or 0.0),
                )
            )
        prefix = "\n\n".join(prefix_parts)
        attached_images = [dict(img) for img in self.pending_images]
        user_msg: dict[str, Any] = {"role": "user", "content": f"{prefix}\n\n{line}"}
        if attached_images:
            user_msg["images"] = attached_images
        self.messages.append(user_msg)
        instructions = build_runtime_prompt()
        is_codex = self.model.startswith("chatgpt_oauth:")
        messages_to_send = list(self.messages)

        self._sync_transcript()
        raw_before = self._read_transcript_text()

        spinner = LiveSpinner(enabled=self.stream_tty, stream=getattr(self, "spinner_stream", None))
        header_printed = False
        turn_tokens: int | None = None
        turn_in: int | None = None
        turn_out: int | None = None
        turn_rl: int | None = None
        need_leading_newline_after_tool = False
        tool_preview_lines = 0
        tool_preview_chars = 0
        tool_preview_truncated = False
        tool_preview_max_lines = 20
        tool_preview_max_chars = 2000

        if is_codex and self.codex_session is None:
            self.codex_session = providers.CodexAppServerSession(
                cwd=self.cwd,
                timeout_s=self.timeout_s,
                transcript_path=self.transcript_path,
            )

        def _on_event(evt: dict[str, Any]) -> None:
            nonlocal header_printed, turn_tokens, turn_in, turn_out, turn_rl, need_leading_newline_after_tool
            nonlocal tool_preview_lines, tool_preview_chars, tool_preview_truncated
            etype = evt.get("type")
            if etype == "status":
                if not header_printed:
                    spinner.update(str(evt.get("text") or "working"))
            elif etype == "tool_start":
                tool_preview_lines = 0
                tool_preview_chars = 0
                tool_preview_truncated = False
                spinner.pause_and_clear()
                if header_printed:
                    self.delta_fn("\n")
                    need_leading_newline_after_tool = True
                self.out_fn(f"  ↳ $ {evt.get('command', '')}")
                if not header_printed:
                    spinner.resume("running tool")
            elif etype == "tool_output":
                raw_chunk = evt.get("chunk")
                if raw_chunk is None:
                    raw_chunk = evt.get("output")
                chunk = str(raw_chunk or "")
                if chunk and not tool_preview_truncated:
                    spinner.pause_and_clear()
                    for raw_line in chunk.splitlines():
                        if tool_preview_lines >= tool_preview_max_lines or tool_preview_chars >= tool_preview_max_chars:
                            self.out_fn("    | ... (streaming output truncated in view)")
                            tool_preview_truncated = True
                            break
                        rem_chars = tool_preview_max_chars - tool_preview_chars
                        if len(raw_line) > rem_chars:
                            self.out_fn(f"    | {raw_line[:rem_chars]}...")
                            tool_preview_lines += 1
                            tool_preview_chars = tool_preview_max_chars
                            self.out_fn("    | ... (streaming output truncated in view)")
                            tool_preview_truncated = True
                            break
                        self.out_fn(f"    | {raw_line}")
                        tool_preview_lines += 1
                        tool_preview_chars += len(raw_line)
                    if not header_printed:
                        spinner.resume("running tool")
            elif etype == "tool_end":
                tool_preview_lines = 0
                tool_preview_chars = 0
                tool_preview_truncated = False
                if not header_printed:
                    spinner.resume("thinking")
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
                timeout_s=self.timeout_s,
                transcript_path=self.transcript_path,
                max_rounds=self.max_rounds if self.max_rounds > 0 else None,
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
                self.messages = [copy.deepcopy(m) for m in edited]
                if self.codex_session:
                    self.codex_session.reset_thread()

            persist_reply = str(res["terminal_reply"] or "") if "terminal_reply" in res else reply
            if persist_reply:
                self.messages.append({"role": "assistant", "content": persist_reply})
            if attached_images:
                self.pending_images.clear()
            self._sync_transcript()

            final_in = res.get("input_tokens") if res.get("input_tokens") is not None else turn_in
            final_out = res.get("output_tokens") if res.get("output_tokens") is not None else turn_out
            raw_cached = res.get("cached_tokens")
            final_cached = int(raw_cached) if raw_cached is not None else None
            final_tok = res.get("tokens") if res.get("tokens") is not None else turn_tokens
            if final_tok is None and ((final_in or 0) > 0 or (final_out or 0) > 0):
                final_tok = int(final_in or 0) + int(final_out or 0)
            if final_tok is None:
                final_in = None
                final_out = None
            if final_tok is not None:
                self.session_tokens += int(final_tok)
            if final_cached is not None and final_cached > 0:
                self.session_cached_tokens += final_cached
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
                "cached_tokens": final_cached,
                "elapsed_s": elapsed_s,
            }

            meter_parts = [f"{elapsed_s:.1f}s"]
            if final_tok is not None:
                if final_in is not None and final_out is not None:
                    if final_cached is not None and final_cached > 0:
                        meter_parts.append(
                            f"{int(final_tok):,} tok ({int(final_in):,} in [{final_cached:,} cached] / {int(final_out):,} out)"
                        )
                    else:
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
        except providers.TurnExecutionError as exc:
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
            if exc.interrupted:
                self.out_fn("[interrupted]\n")
            else:
                self.out_fn(f"[error] {exc}\n")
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


def run_headless(
    session: VelaSession,
    prompt: str,
    *,
    output_format: str = "text",
    timeout_s: float = 0.0,
    max_rounds: int = 0,
    transcript_out: Path | str | None = None,
    images: list[str | Path | dict[str, str]] | None = None,
    stdout: Any = None,
    stderr: Any = None,
) -> int:
    """Execute a single prompt non-interactively and emit text, json, or stream-json output."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    t0 = time.monotonic()

    def _write_transcript(transcript: list[dict[str, Any]]) -> None:
        if transcript_out is None:
            return
        try:
            providers._atomic_write_text(
                Path(transcript_out).expanduser(),
                json.dumps(transcript, ensure_ascii=False, indent=2),
            )
        except OSError as write_exc:
            err.write(f"[warning] Failed to write transcript: {write_exc}\n")
            err.flush()

    def _build_summary(
        *,
        ok: bool,
        model: str,
        provider: str,
        reply: str,
        elapsed_ms: int,
        tokens: int | None,
        input_tokens: int | None,
        output_tokens: int | None,
        cached_tokens: int | None,
        cache_write_tokens: int | None,
        usd: float | None,
        tool_rounds: int,
        tool_calls: int,
        finish_reason: str | None,
        warning: str,
        error: str | None,
        transcript: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "ok": ok,
            "model": model,
            "provider": provider,
            "cwd": str(session.cwd),
            "reply": reply,
            "elapsed_ms": elapsed_ms,
            "tokens": tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
            "usd": usd,
            "tool_rounds": tool_rounds,
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "warning": warning,
            "error": error,
            "transcript": transcript,
        }

    def _json_dumps(obj: Any, *, compact: bool = False) -> str:
        enc = (getattr(out, "encoding", "") or "").lower()
        ensure_ascii = bool(enc and "utf" not in enc)
        if compact:
            return json.dumps(obj, ensure_ascii=ensure_ascii, separators=(",", ":"))
        return json.dumps(obj, ensure_ascii=ensure_ascii)

    def _emit_summary(summary: dict[str, Any]) -> None:
        if output_format == "json":
            out.write(_json_dumps(summary) + "\n")
            out.flush()
        elif output_format == "stream-json":
            result_evt = {"type": "result", **summary}
            out.write(_json_dumps(result_evt, compact=True) + "\n")
            out.flush()

    try:
        if not session.model:
            error_msg = "No active model/account connected. Pass --model or run /login first."
            transcript_snap = [copy.deepcopy(m) for m in session.messages]
            summary = _build_summary(
                ok=False,
                model="",
                provider="",
                reply="",
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                tokens=None,
                input_tokens=None,
                output_tokens=None,
                cached_tokens=None,
                cache_write_tokens=None,
                usd=None,
                tool_rounds=0,
                tool_calls=0,
                finish_reason=None,
                warning="",
                error=error_msg,
                transcript=transcript_snap,
            )
            _write_transcript(transcript_snap)
            if output_format == "text":
                err.write(f"[error] {error_msg}\n")
                err.flush()
            else:
                _emit_summary(summary)
            return 1

        effective_timeout = float(timeout_s) if timeout_s else float(getattr(session, "timeout_s", 0.0))
        eff_max_rounds = int(max_rounds) if max_rounds > 0 else int(getattr(session, "max_rounds", 0))
        provider_fallback = session.model.split(":", 1)[0] if ":" in session.model else ""

        validated_images: list[dict[str, str]] = []
        if images:
            try:
                for entry in images:
                    if isinstance(entry, dict):
                        raw_path = entry.get("path")
                        if not isinstance(raw_path, str) or not raw_path.strip():
                            raise ValueError("Image attachment dictionary must contain a non-empty 'path'.")
                        validated_images.append(providers.validate_image_path(raw_path, cwd=session.cwd))
                    elif isinstance(entry, (str, Path)):
                        validated_images.append(providers.validate_image_path(entry, cwd=session.cwd))
                    else:
                        raise ValueError(f"Unsupported image attachment entry: {entry!r}")
            except ValueError as img_exc:
                error_msg = str(img_exc)
                transcript_snap = [copy.deepcopy(m) for m in session.messages]
                summary = _build_summary(
                    ok=False,
                    model=session.model,
                    provider=provider_fallback,
                    reply="",
                    elapsed_ms=int((time.monotonic() - t0) * 1000),
                    tokens=None,
                    input_tokens=None,
                    output_tokens=None,
                    cached_tokens=None,
                    cache_write_tokens=None,
                    usd=None,
                    tool_rounds=0,
                    tool_calls=0,
                    finish_reason=None,
                    warning="",
                    error=error_msg,
                    transcript=transcript_snap,
                )
                _write_transcript(transcript_snap)
                if output_format == "text":
                    err.write(f"[error] {error_msg}\n")
                    err.flush()
                else:
                    _emit_summary(summary)
                return 1

        prefix = format_session_header(session.cwd, session.transcript_path)
        user_msg: dict[str, Any] = {"role": "user", "content": f"{prefix}\n\n{prompt}"}
        if validated_images:
            user_msg["images"] = validated_images
        session.messages.append(user_msg)
        instructions = build_runtime_prompt()
        is_codex = session.model.startswith("chatgpt_oauth:")
        messages_to_send = list(session.messages)

        session._sync_transcript()
        raw_before = session._read_transcript_text()

        if is_codex and session.codex_session is None:
            session.codex_session = providers.CodexAppServerSession(
                cwd=session.cwd,
                timeout_s=effective_timeout,
                transcript_path=session.transcript_path,
            )

        streamed_any_delta = False
        last_delta_ended_nl = False
        streamed_chunks: list[str] = []
        evt_tokens: int | None = None
        evt_in: int | None = None
        evt_out: int | None = None
        evt_cached: int | None = None
        evt_tool_calls = 0

        def _on_event(evt: dict[str, Any]) -> None:
            nonlocal streamed_any_delta, last_delta_ended_nl, evt_tokens, evt_in, evt_out, evt_cached, evt_tool_calls
            etype = evt.get("type")
            if etype == "delta":
                delta = str(evt.get("text") or "")
                if delta:
                    streamed_chunks.append(delta)
                    if output_format == "text":
                        out.write(delta)
                        out.flush()
                        streamed_any_delta = True
                        last_delta_ended_nl = delta.endswith("\n")
            elif etype == "tool_start":
                evt_tool_calls += 1
                if output_format == "text":
                    err.write(f"  $ {evt.get('command', '')}\n")
                    err.flush()
            elif etype == "usage":
                if evt.get("total_tokens") is not None:
                    evt_tokens = int(evt["total_tokens"])
                if evt.get("input_tokens") is not None:
                    evt_in = int(evt["input_tokens"])
                if evt.get("output_tokens") is not None:
                    evt_out = int(evt["output_tokens"])
                if evt.get("cached_tokens") is not None:
                    evt_cached = int(evt["cached_tokens"])

            if output_format == "stream-json" and etype in (
                "status",
                "tool_start",
                "tool_output",
                "tool_end",
                "delta",
                "usage",
            ):
                out.write(_json_dumps(evt, compact=True) + "\n")
                out.flush()

        def _sync_edited_transcript(edited: Any) -> None:
            if edited is None:
                raw_after = session._read_transcript_text()
                if raw_after is not None and raw_after != raw_before:
                    edited = providers.parse_valid_transcript(raw_after)
            if isinstance(edited, list) and edited:
                session.messages = [copy.deepcopy(m) for m in edited]

        try:
            res = providers.stream_model_messages(
                session.model,
                messages_to_send,
                session.env_path,
                system_prompt=instructions,
                cwd=session.cwd,
                on_event=_on_event,
                codex_session=session.codex_session,
                timeout_s=effective_timeout,
                transcript_path=session.transcript_path,
                max_rounds=eff_max_rounds if eff_max_rounds > 0 else None,
            )
            reply = str(res.get("reply") or "")
            _sync_edited_transcript(res.get("transcript_messages"))
            persist_reply = str(res["terminal_reply"] or "") if "terminal_reply" in res else reply
            if persist_reply:
                session.messages.append({"role": "assistant", "content": persist_reply})

            final_in = res.get("input_tokens") if res.get("input_tokens") is not None else evt_in
            final_out = res.get("output_tokens") if res.get("output_tokens") is not None else evt_out
            final_cached = res.get("cached_tokens") if res.get("cached_tokens") is not None else evt_cached
            final_cache_write = res.get("cache_write_tokens")
            final_tok = res.get("tokens") if res.get("tokens") is not None else evt_tokens
            if final_tok is None and ((final_in or 0) > 0 or (final_out or 0) > 0):
                final_tok = int(final_in or 0) + int(final_out or 0)

            raw_fr = res.get("finish_reason")
            finish_reason = str(raw_fr).strip() if raw_fr is not None and str(raw_fr).strip() else None
            warning = str(res.get("warning") or "").strip()
            elapsed_ms = int(
                res["elapsed_ms"] if res.get("elapsed_ms") is not None else (time.monotonic() - t0) * 1000
            )
            transcript_snap = [copy.deepcopy(m) for m in session.messages]
            summary = _build_summary(
                ok=True,
                model=str(res.get("model") or session.model),
                provider=str(res.get("provider") or provider_fallback),
                reply=reply,
                elapsed_ms=elapsed_ms,
                tokens=int(final_tok) if final_tok is not None else None,
                input_tokens=int(final_in) if final_in is not None else None,
                output_tokens=int(final_out) if final_out is not None else None,
                cached_tokens=int(final_cached) if final_cached is not None else None,
                cache_write_tokens=int(final_cache_write) if final_cache_write is not None else None,
                usd=float(res["usd"]) if res.get("usd") is not None else None,
                tool_rounds=int(res.get("tool_rounds") or 0),
                tool_calls=int(res.get("tool_calls") or 0),
                finish_reason=finish_reason,
                warning=warning,
                error=None,
                transcript=transcript_snap,
            )
            _write_transcript(transcript_snap)

            if output_format == "text":
                if not streamed_any_delta and reply:
                    out.write(reply)
                    streamed_any_delta = True
                    last_delta_ended_nl = reply.endswith("\n")
                if streamed_any_delta and not last_delta_ended_nl:
                    out.write("\n")
                out.flush()
                if warning:
                    err.write(f"[warning] {warning}\n")
                    err.flush()
            else:
                _emit_summary(summary)
            return 0
        except (providers.TurnExecutionError, KeyboardInterrupt, Exception) as exc:
            if isinstance(exc, providers.TurnExecutionError):
                partial = dict(exc.partial_result or {})
                interrupted = bool(exc.interrupted)
                error_msg = "interrupted" if interrupted else (str(exc) or exc.__class__.__name__)
                rc = 130 if interrupted else 1
            elif isinstance(exc, KeyboardInterrupt):
                partial = {}
                interrupted = True
                error_msg = "interrupted"
                rc = 130
            else:
                partial = {}
                interrupted = False
                error_msg = str(exc) or exc.__class__.__name__
                rc = 1

            _sync_edited_transcript(partial.get("transcript_messages"))
            partial_reply = str(partial.get("reply") or "".join(streamed_chunks).strip())
            if "terminal_reply" in partial:
                persist_partial_reply = str(partial.get("terminal_reply") or "")
            elif partial.get("transcript_messages") is not None:
                persist_partial_reply = ""
            else:
                persist_partial_reply = partial_reply
            if persist_partial_reply:
                session.messages.append({"role": "assistant", "content": persist_partial_reply})

            p_in = partial.get("input_tokens") if partial.get("input_tokens") is not None else evt_in
            p_out = partial.get("output_tokens") if partial.get("output_tokens") is not None else evt_out
            p_cached = partial.get("cached_tokens") if partial.get("cached_tokens") is not None else evt_cached
            p_cache_write = partial.get("cache_write_tokens")
            p_tok = partial.get("tokens") if partial.get("tokens") is not None else evt_tokens
            if p_tok is None and ((p_in or 0) > 0 or (p_out or 0) > 0):
                p_tok = int(p_in or 0) + int(p_out or 0)
            p_usd = float(partial["usd"]) if partial.get("usd") is not None else None
            p_tool_rounds = int(partial.get("tool_rounds") or 0)
            p_tool_calls = int(partial["tool_calls"] if partial.get("tool_calls") is not None else evt_tool_calls)
            p_elapsed_ms = int(
                partial["elapsed_ms"] if partial.get("elapsed_ms") is not None else (time.monotonic() - t0) * 1000
            )
            raw_p_fr = partial.get("finish_reason")
            p_finish_reason = str(raw_p_fr).strip() if raw_p_fr is not None and str(raw_p_fr).strip() else None
            p_warning = str(partial.get("warning") or "").strip()

            transcript_snap = [copy.deepcopy(m) for m in session.messages]
            summary = _build_summary(
                ok=False,
                model=str(partial.get("model") or session.model),
                provider=str(partial.get("provider") or provider_fallback),
                reply=partial_reply,
                elapsed_ms=p_elapsed_ms,
                tokens=int(p_tok) if p_tok is not None else None,
                input_tokens=int(p_in) if p_in is not None else None,
                output_tokens=int(p_out) if p_out is not None else None,
                cached_tokens=int(p_cached) if p_cached is not None else None,
                cache_write_tokens=int(p_cache_write) if p_cache_write is not None else None,
                usd=p_usd,
                tool_rounds=p_tool_rounds,
                tool_calls=p_tool_calls,
                finish_reason=p_finish_reason,
                warning=p_warning,
                error=error_msg,
                transcript=transcript_snap,
            )
            _write_transcript(transcript_snap)

            if output_format == "text":
                if streamed_any_delta and not last_delta_ended_nl:
                    out.write("\n")
                    out.flush()
                if interrupted:
                    err.write("[interrupted]\n")
                else:
                    err.write(f"[error] {error_msg}\n")
                err.flush()
            else:
                _emit_summary(summary)
            return rc
    finally:
        session.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="vela", description="Vela CLI")
    parser.add_argument("--commands", action="store_true", help="List commands offline and exit")
    parser.add_argument("--model", default=None, help="Initial model spec (<provider>:<slug> or OpenRouter slug)")
    parser.add_argument("--env", default=str(DEFAULT_ENV_PATH), help="Path to Vela provider settings")
    parser.add_argument("--cwd", default=None, help="Initial workspace directory")
    parser.add_argument("-p", "--prompt", default=None, help="Run a single prompt non-interactively ('-' reads stdin)")
    parser.add_argument(
        "--output-format",
        choices=("text", "json", "stream-json"),
        default="text",
        help="Output format for headless mode",
    )
    parser.add_argument("--timeout", type=float, default=0.0, help="Hard wall-clock turn timeout in seconds (0 = unlimited)")
    parser.add_argument("--max-rounds", type=int, default=0, help="Maximum tool rounds per turn (0 = unlimited)")
    parser.add_argument("--transcript-out", default=None, help="Write final transcript JSON to this path in headless mode")
    parser.add_argument("--image", action="append", default=None, help="Attach image file path (repeatable)")
    args = parser.parse_args()
    if args.commands:
        Commands.print_commands()
        return

    if args.cwd and not Path(args.cwd).expanduser().is_dir():
        parser.error("--cwd must point to an existing directory")
    if args.timeout < 0:
        parser.error("--timeout must be >= 0")
    if args.max_rounds < 0:
        parser.error("--max-rounds must be >= 0")
    validated_images: list[dict[str, str]] = []
    if args.image:
        img_cwd = Path(args.cwd).expanduser() if args.cwd else Path.cwd()
        for img_path in args.image:
            try:
                validated_images.append(providers.validate_image_path(img_path, cwd=img_cwd))
            except ValueError as exc:
                parser.error(str(exc))
    if args.model:
        try:
            args.model = VelaSession._canonical(args.model)
        except ValueError as exc:
            parser.error(str(exc))

    stdin_is_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
    headless = (args.prompt is not None) or (not stdin_is_tty)

    if headless:
        if args.prompt is None or args.prompt == "-":
            prompt_text = sys.stdin.read()
        else:
            prompt_text = args.prompt
        session = VelaSession(
            env_path=Path(args.env),
            initial_model=args.model,
            cwd=Path(args.cwd).expanduser() if args.cwd else None,
            stream_tty=False,
            timeout_s=args.timeout,
            max_rounds=args.max_rounds,
            skip_status_check=bool(args.model),
        )
        rc = run_headless(
            session,
            prompt_text,
            output_format=args.output_format,
            timeout_s=args.timeout,
            max_rounds=args.max_rounds,
            transcript_out=args.transcript_out,
            images=args.image,
        )
        if rc != 0:
            raise SystemExit(rc)
        return

    session = VelaSession(
        env_path=Path(args.env),
        initial_model=args.model,
        cwd=Path(args.cwd).expanduser() if args.cwd else None,
        timeout_s=args.timeout,
        max_rounds=args.max_rounds,
    )
    if validated_images:
        session.pending_images.extend(dict(img) for img in validated_images)
    session.run()


if __name__ == "__main__":
    main()
