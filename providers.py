from __future__ import annotations
import base64
import copy
import hashlib
import html
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable

BASE_DIR = Path(__file__).resolve().parent
CACHE_TTL_SECONDS = 60.0
API_KEY_NAMES = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
URL_RE = re.compile(r"https://[^\s\"'<>]+")
GLOG_RE = re.compile(r"^[IWEF]\d{4}\s+\d{2}:\d{2}:\d{2}")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BASH_MAX_OUTPUT_CHARS = 30_000
BASH_TOOL_DESCRIPTION = "Execute a bash command in the workspace directory."
DEFAULT_MAX_TOOL_ROUNDS = 0
MAX_TOOL_ROUNDS = DEFAULT_MAX_TOOL_ROUNDS
DEFAULT_ANTHROPIC_MAX_TOKENS = 16384
SUPPORTED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
_IMAGE_EXT_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
AGY_MINIMAL_AGENT_BODY = (
    "---\n"
    "name: vela-shell\n"
    "description: Minimal Vela agent with shell execution only.\n"
    "tools:\n"
    "  - run_command\n"
    "---\n"
    "You are working inside Vela CLI with shell access via `run_command`. "
    "Follow the session context and instructions provided in the user prompt. "
    "Be concise, inspect before guessing, verify changes when appropriate, and never "
    "claim you inspected a file or ran a command unless you did.\n"
)
BASH_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "description": "Shell command to run."},
        "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (1-86400, default 120)."},
    },
    "required": ["command"],
}
_bash_probe_cache: dict[str, bool] = {}
LEGACY_GOOGLE_OAUTH_SLUGS = {
    "gemini-4-neon": "gemini-4-neon-medium",
    "gemini-4-hydrogen": "gemini-4-hydrogen-medium",
    "gemini-4-carbon": "gemini-4-carbon-medium",
}


_cache_lock = threading.Lock()
_model_cache: dict[str, tuple[float, str, list[dict[str, Any]]]] = {}

QUOTA_TTL_SECONDS = 90.0
_quota_lock = threading.Lock()
_quota_cache: tuple[float, list[dict[str, Any]]] | None = None
_quota_refreshing = False
_usage_tls = threading.local()

_login_lock = threading.Lock()
_login_sessions: dict[str, dict[str, Any]] = {}


class TurnExecutionError(RuntimeError):
    """Turn-level failure carrying partial telemetry accumulated before error or interruption."""

    def __init__(
        self,
        message: str,
        *,
        partial_result: dict[str, Any] | None = None,
        interrupted: bool = False,
    ) -> None:
        super().__init__(message)
        self.partial_result: dict[str, Any] = dict(partial_result) if partial_result is not None else {}
        self.interrupted: bool = bool(interrupted)


def parse_codex_tokens_used(text: str) -> int | None:
    matches = re.findall(r"tokens used\s*\r?\n\s*([\d,]+)", text or "", re.IGNORECASE)
    if not matches:
        return None
    try:
        return int(matches[-1].replace(",", ""))
    except ValueError:
        return None


def parse_codex_rate_limits(rate_result: dict[str, Any]) -> dict[str, Any]:
    rl = (rate_result or {}).get("rateLimits") or {}
    plan = str(rl.get("planType") or "oauth").upper()
    buckets: list[dict[str, Any]] = []
    parts: list[str] = []
    for key in ("primary", "secondary"):
        win = rl.get(key)
        if not isinstance(win, dict) or win.get("usedPercent") is None:
            continue
        used = float(win.get("usedPercent") or 0.0)
        rem_pct = round(max(0.0, 100.0 - used), 1)
        mins = int(win.get("windowDurationMins") or 0)
        win_name = "Weekly" if mins >= 10000 else ("5h" if mins == 300 else (f"{mins}m" if mins else key))
        buckets.append({"name": win_name, "remaining_pct": rem_pct, "resets_at": win.get("resetsAt")})
        parts.append(f"{rem_pct:.1f}% {win_name.lower()} left")

    credits = rl.get("credits") or {}
    if credits.get("hasCredits") and credits.get("balance") is not None:
        try:
            bal = int(round(float(credits["balance"])))
            parts.append(f"{bal:,} cr")
        except (TypeError, ValueError):
            pass

    return {
        "provider": "chatgpt_oauth",
        "label": f"ChatGPT OAuth ({plan})",
        "ok": True,
        "summary": " • ".join(parts) if parts else "Active",
        "buckets": buckets,
    }


def parse_agy_usage_json(raw_stdout: str) -> dict[str, Any] | None:
    text = (raw_stdout or "").strip()
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except Exception:
        return None
    groups = (((payload.get("command") or {}).get("data") or {}).get("groups")) or []
    if not isinstance(groups, list) or not groups:
        return None

    buckets: list[dict[str, Any]] = []
    gem_parts: list[str] = []
    for grp in groups:
        gname = str(grp.get("name") or "")
        short_g = "Gemini" if "gemini" in gname.lower() else ("3P" if ("claude" in gname.lower() or "gpt" in gname.lower()) else gname[:10])
        for b in grp.get("buckets") or []:
            if b.get("remaining_fraction") is None:
                continue
            frac = float(b["remaining_fraction"])
            rem_pct = round(max(0.0, min(100.0, frac * 100.0)), 1)
            win = str(b.get("window") or b.get("name") or "")
            label = f"{short_g} {win}".strip()
            buckets.append({"name": label, "remaining_pct": rem_pct, "resets_at": b.get("reset_time")})
            if short_g == "Gemini":
                gem_parts.append(f"{rem_pct:.1f}% {'wk' if win == 'weekly' else win}")

    return {
        "provider": "google_oauth",
        "label": "Google Gemini OAuth",
        "ok": True,
        "summary": f"Gemini: {' / '.join(gem_parts)}" if gem_parts else f"{len(buckets)} quota windows active",
        "buckets": buckets,
    }


def _fetch_chatgpt_oauth_usage(timeout_s: float = 5.0) -> dict[str, Any] | None:
    bin_path = find_codex_bin()
    if not bin_path:
        return None
    proc = subprocess.Popen(
        [bin_path, "app-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW,
    )
    q: queue.Queue[str | None] = queue.Queue()

    def _pump() -> None:
        try:
            if proc.stdout:
                for line in proc.stdout:
                    q.put(line)
        finally:
            q.put(None)

    threading.Thread(target=_pump, daemon=True).start()
    try:
        if proc.stdin is None:
            return None
        req1 = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "vela", "version": "1.0"}}})
        notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        req2 = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "account/rateLimits/read", "params": {}})
        proc.stdin.write(req1 + "\n" + notif + "\n" + req2 + "\n")
        proc.stdin.flush()

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                line = q.get(timeout=max(0.05, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                break
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if msg.get("id") == 2 and "result" in msg:
                return parse_codex_rate_limits(msg["result"])
    except Exception:
        return None
    finally:
        try:
            proc.kill()
        except OSError:
            pass
    return None


def _fetch_google_oauth_usage() -> dict[str, Any] | None:
    bin_path = find_agy_bin()
    if not bin_path:
        return None
    try:
        res = _run_cli([bin_path, "usage", "--json"], timeout_s=8.0)
        return parse_agy_usage_json(res.stdout or "")
    except Exception:
        return None


def _fetch_openrouter_usage(env_path: Path) -> dict[str, Any] | None:
    key = _resolve_key(env_path, "OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        data = _http_json("https://openrouter.ai/api/v1/credits", headers={"Authorization": f"Bearer {key}"}, timeout_s=6.0)
        d = data.get("data") or {}
        total = float(d["total_credits"])
        used = float(d["total_usage"])
        rem = max(0.0, total - used)
        rem_pct = round((rem / total) * 100.0, 1) if total > 0 else 0.0
        return {
            "provider": "openrouter",
            "label": "OpenRouter API",
            "ok": True,
            "remaining_usd": round(rem, 2),
            "total_usd": round(total, 2),
            "summary": f"${rem:.2f} / ${total:.2f} left",
            "buckets": [{"name": "Credits", "remaining_pct": rem_pct}],
        }
    except Exception:
        return None


def get_account_quotas(env_path: Path, force_refresh: bool = False) -> list[dict[str, Any]]:
    """Return cached remaining quota/credit info across linked OAuth & OpenRouter accounts."""
    global _quota_cache, _quota_refreshing

    def _refresh_sync() -> list[dict[str, Any]]:
        global _quota_cache, _quota_refreshing
        try:
            statuses = {s["id"]: s for s in get_all_provider_statuses(env_path)}
            jobs = []
            with ThreadPoolExecutor(max_workers=3) as pool:
                if statuses.get("chatgpt_oauth", {}).get("authenticated"):
                    jobs.append(pool.submit(_fetch_chatgpt_oauth_usage))
                if statuses.get("google_oauth", {}).get("authenticated"):
                    jobs.append(pool.submit(_fetch_google_oauth_usage))
                if statuses.get("openrouter", {}).get("authenticated"):
                    jobs.append(pool.submit(_fetch_openrouter_usage, env_path))
                out = [r for r in (j.result() for j in jobs) if r]
            with _quota_lock:
                _quota_cache = (time.monotonic(), out)
                return list(out)
        finally:
            with _quota_lock:
                _quota_refreshing = False

    if force_refresh:
        with _quota_lock:
            _quota_refreshing = True
        return _refresh_sync()

    with _quota_lock:
        cached = _quota_cache
        is_fresh = cached is not None and (time.monotonic() - cached[0]) < QUOTA_TTL_SECONDS
        should_spawn = not is_fresh and not _quota_refreshing
        if should_spawn:
            _quota_refreshing = True

    if should_spawn:
        threading.Thread(target=_refresh_sync, name="VelaQuotaRefresh", daemon=True).start()

    return list(cached[1]) if cached is not None else []


def _find_cli_bin(name: str, candidates: list[Path]) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def find_codex_bin() -> str | None:
    home = Path.home()
    return _find_cli_bin("codex", [
        home / "AppData/Local/Programs/OpenAI/Codex/bin/codex.exe",
        home / "AppData/Roaming/npm/codex.cmd",
        home / ".local/bin/codex.exe",
    ])


def find_agy_bin() -> str | None:
    home = Path.home()
    return _find_cli_bin("agy", [
        home / "AppData/Local/agy/bin/agy.exe",
        home / ".local/bin/agy.exe",
    ])


def _is_windows() -> bool:
    return os.name == "nt"


def find_bash_bin() -> str | None:
    """Resolve a usable bash binary, probing on Windows to avoid broken sandboxes."""
    candidate = _find_cli_bin("bash", [
        Path("C:/Program Files/Git/bin/bash.exe"),
        Path("C:/Program Files (x86)/Git/bin/bash.exe"),
        Path.home() / "AppData/Local/Programs/Git/bin/bash.exe",
    ])
    if not candidate:
        return None
    if _is_windows():
        usable = _bash_probe_cache.get(candidate)
        if usable is None:
            try:
                res = subprocess.run(
                    [candidate, "-c", "exit 0"],
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                    timeout=5.0,
                    creationflags=NO_WINDOW,
                )
                usable = res.returncode == 0
            except (OSError, subprocess.SubprocessError):
                usable = False
            _bash_probe_cache[candidate] = usable
        if not usable:
            return None
    return candidate


def read_env_dict(env_path: Path) -> dict[str, str]:
    """Read KEY=VALUE pairs from a .env file, falling back to process env if absent."""
    env: dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                v = v[1:-1]
            if k and v:
                env[k] = v
    return env


def configured_key_status(env_path: Path) -> dict[str, bool]:
    env = read_env_dict(env_path)
    return {k: bool(env.get(k)) for k in API_KEY_NAMES}


def _resolve_key(env_path: Path, key_name: str) -> str:
    env = read_env_dict(env_path)
    return (env.get(key_name) or os.environ.get(key_name) or "").strip()


def write_env_keys(env_path: Path, keys: dict[str, str]) -> None:
    """Update or clear KEY=VALUE entries in env_path and sync process environment."""
    existing: dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw_line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                ek, ev = stripped.split("=", 1)
                existing[ek.strip()] = ev.strip()
    for k, v in keys.items():
        if v == "__CLEAR__":
            existing.pop(k, None)
            os.environ.pop(k, None)
        elif v:
            safe_v = str(v).replace('"', "").replace("\n", "").replace("\r", "").strip()
            if safe_v:
                existing[k] = f'"{safe_v}"'
                os.environ[k] = safe_v
    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{k}={v}" for k, v in existing.items()]
    env_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def invalidate_model_cache() -> None:
    with _cache_lock:
        _model_cache.clear()


def _run_cli(cmd: list[str], timeout_s: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=timeout_s,
        creationflags=NO_WINDOW,
    )


def _clamp_bash_timeout(raw: Any, default: int = 120) -> int:
    """Clamp a tool timeout in seconds into [1, 86400], falling back to default."""
    if raw is None or isinstance(raw, bool):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(1, min(86400, value))


def _kill_windows_descendants(root_pid: int) -> None:
    """Terminate descendant processes of root_pid via Win32 Toolhelp snapshot (stdlib ctypes)."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        TH32CS_SNAPPROCESS = 0x00000002
        PROCESS_TERMINATE = 0x0001
        INVALID_HANDLE_VALUE = wt.HANDLE(-1).value

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wt.DWORD),
                ("cntUsage", wt.DWORD),
                ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wt.DWORD),
                ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD),
                ("pcPriClassBase", wt.LONG),
                ("dwFlags", wt.DWORD),
                ("szExeFile", wt.WCHAR * 260),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wt.HANDLE
        kernel32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.c_void_p]
        kernel32.Process32FirstW.restype = wt.BOOL
        kernel32.Process32NextW.argtypes = [wt.HANDLE, ctypes.c_void_p]
        kernel32.Process32NextW.restype = wt.BOOL
        kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        kernel32.OpenProcess.restype = wt.HANDLE
        kernel32.TerminateProcess.argtypes = [wt.HANDLE, wt.UINT]
        kernel32.TerminateProcess.restype = wt.BOOL
        kernel32.CloseHandle.argtypes = [wt.HANDLE]
        kernel32.CloseHandle.restype = wt.BOOL

        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == INVALID_HANDLE_VALUE:
            return
        children: dict[int, list[int]] = {}
        try:
            pe = _PROCESSENTRY32W()
            pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            if kernel32.Process32FirstW(snap, ctypes.byref(pe)):
                while True:
                    children.setdefault(int(pe.th32ParentProcessID), []).append(int(pe.th32ProcessID))
                    if not kernel32.Process32NextW(snap, ctypes.byref(pe)):
                        break
        finally:
            kernel32.CloseHandle(snap)

        to_kill: list[int] = []
        stack = [root_pid]
        seen = {root_pid}
        while stack:
            cur = stack.pop()
            for ch in children.get(cur, ()):
                if ch not in seen:
                    seen.add(ch)
                    to_kill.append(ch)
                    stack.append(ch)

        for child_pid in reversed(to_kill):
            handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, child_pid)
            if handle:
                try:
                    kernel32.TerminateProcess(handle, 1)
                finally:
                    kernel32.CloseHandle(handle)
    except Exception:
        pass


def _kill_process_tree(proc: Any, *, drain: bool = True) -> str:
    """Terminate a subprocess and its descendants, optionally draining stdout without hanging."""
    pid = getattr(proc, "pid", None)
    has_int_pid = isinstance(pid, int) and not isinstance(pid, bool) and pid > 0
    if not _is_windows():
        if has_int_pid:
            try:
                os.killpg(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                proc.kill()
            except OSError:
                pass
    else:
        if has_int_pid:
            taskkill_ok = False
            try:
                tk = subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(pid)],
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                    timeout=5.0,
                    creationflags=NO_WINDOW,
                )
                taskkill_ok = tk.returncode == 0
            except (OSError, subprocess.SubprocessError):
                taskkill_ok = False
            if not taskkill_ok:
                _kill_windows_descendants(pid)
        try:
            proc.kill()
        except OSError:
            pass

    if not drain:
        try:
            proc.wait(timeout=5.0)
        except (subprocess.TimeoutExpired, OSError):
            pass
        return ""

    stdout = getattr(proc, "stdout", None)
    try:
        output, _ = proc.communicate(timeout=5.0)
        return output or ""
    except (subprocess.TimeoutExpired, OSError, ValueError):
        if stdout is not None:
            try:
                stdout.close()
            except OSError:
                pass
        return ""


def _build_vela_env(cwd: Path, transcript_path: Path | None = None) -> dict[str, str]:
    """Build subprocess environment with Vela workspace and transcript paths."""
    env = dict(os.environ)
    env["VELA_CWD"] = str(cwd)
    if transcript_path is not None:
        env["VELA_TRANSCRIPT"] = str(transcript_path)
    else:
        env.pop("VELA_TRANSCRIPT", None)
    return env


def _run_bash_tool(
    command: str,
    cwd: Path,
    timeout_seconds: Any = 120,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    transcript_path: Path | None = None,
    deadline: float | None = None,
) -> str:
    """Run a shell command in cwd with timeout, event emission, and output truncation."""
    if deadline is not None and (deadline - time.monotonic()) <= 0:
        raise TimeoutError("Turn timed out.")
    t0 = time.monotonic()
    cmd_display = command.strip()
    _emit_event(on_event, {"type": "tool_start", "command": cmd_display})
    timeout = _clamp_bash_timeout(timeout_seconds)
    bash_bin = find_bash_bin()
    is_win = _is_windows()
    if bash_bin:
        cmd = [bash_bin, "-lc", command]
    elif is_win:
        cmd = ["powershell.exe", "-NoProfile", "-Command", command]
    else:
        cmd = ["/bin/sh", "-c", command]

    def _elapsed_ms() -> int:
        return int((time.monotonic() - t0) * 1000)

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(cwd),
            env=_build_vela_env(cwd, transcript_path),
            creationflags=NO_WINDOW,
            start_new_session=(not is_win),
        )
    except OSError as exc:
        _emit_event(
            on_event,
            {
                "type": "tool_end",
                "command": cmd_display,
                "exit_code": -1,
                "timed_out": False,
                "elapsed_ms": _elapsed_ms(),
            },
        )
        return f"[error launching command: {exc}]\n[exit_code: -1]"

    remaining: float | None = None
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _kill_process_tree(proc, drain=False)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except (OSError, ValueError):
                    pass
            _emit_event(
                on_event,
                {
                    "type": "tool_end",
                    "command": cmd_display,
                    "exit_code": -1,
                    "timed_out": True,
                    "elapsed_ms": _elapsed_ms(),
                },
            )
            raise TimeoutError("Turn timed out.")
        effective_timeout = min(float(timeout), remaining)
    else:
        effective_timeout = float(timeout)

    stdout = proc.stdout
    chunks: list[str] = []
    emit_lock = threading.Lock()
    stop_emitting = False

    def _reader() -> None:
        if stdout is None:
            return
        try:
            for chunk in iter(stdout.readline, ""):
                if not chunk:
                    break
                with emit_lock:
                    if stop_emitting:
                        return
                    chunks.append(chunk)
                    _emit_event(
                        on_event,
                        {"type": "tool_output", "command": cmd_display, "chunk": chunk},
                    )
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=_reader, name="VelaBashReader", daemon=True)
    reader.start()

    timed_out = False
    joined = False
    try:
        rc = proc.wait(timeout=effective_timeout)
        if not isinstance(rc, int):
            rc = 0
        reader.join(timeout=2.0)
        joined = True
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc, drain=False)
        reader.join(timeout=2.0)
        joined = True
        is_turn_timeout = deadline is not None and (
            time.monotonic() >= deadline or (remaining is not None and remaining < float(timeout))
        )
        if is_turn_timeout:
            with emit_lock:
                stop_emitting = True
                _emit_event(
                    on_event,
                    {
                        "type": "tool_end",
                        "command": cmd_display,
                        "exit_code": -1,
                        "timed_out": True,
                        "elapsed_ms": _elapsed_ms(),
                    },
                )
            raise TimeoutError("Turn timed out.")
        timed_out = True
        rc = -1
    except KeyboardInterrupt:
        _kill_process_tree(proc, drain=False)
        reader.join(timeout=2.0)
        joined = True
        raise
    finally:
        if not joined:
            reader.join(timeout=2.0)
        with emit_lock:
            stop_emitting = True
        if stdout is not None and not reader.is_alive():
            try:
                stdout.close()
            except (OSError, ValueError):
                pass

    with emit_lock:
        text = "".join(chunks)
        _emit_event(
            on_event,
            {
                "type": "tool_end",
                "command": cmd_display,
                "exit_code": rc,
                "timed_out": timed_out,
                "elapsed_ms": _elapsed_ms(),
            },
        )

    if len(text) > BASH_MAX_OUTPUT_CHARS:
        half = BASH_MAX_OUTPUT_CHARS // 2
        omitted = len(text) - BASH_MAX_OUTPUT_CHARS
        text = f"{text[:half]}\n... [truncated {omitted} chars] ...\n{text[-half:]}"

    parts: list[str] = []
    if text:
        parts.append(text.rstrip("\n"))
    if timed_out:
        parts.append(f"[timed out after {timeout}s]")
    parts.append(f"[exit_code: {rc}]")
    return "\n".join(parts)


def _http_json(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json", **(headers or {})}
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"HTTP {exc.code}: {body[:240] or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error: {exc.reason}") from exc


def _extract_model_list_items(items: list[Any], provider: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            slug = item.strip()
            name = slug
        elif isinstance(item, dict):
            if item.get("visibility") == "hidden":
                continue
            slug = str(item.get("slug") or item.get("id") or item.get("model") or "").strip()
            name = str(item.get("display_name") or item.get("name") or slug).strip()
        else:
            continue
        if not slug or slug in seen:
            continue
        seen.add(slug)
        out.append({"id": f"{provider}:{slug}", "slug": slug, "name": name, "provider": provider})
    return out


def parse_codex_models_cache(cache_path: Path) -> list[dict[str, Any]]:
    if not cache_path.exists():
        return []
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    raw_models = data.get("models") if isinstance(data, dict) else data
    if not isinstance(raw_models, list):
        return []
    return _extract_model_list_items(raw_models, "chatgpt_oauth")


def parse_agy_models_output(raw_text: str) -> list[dict[str, Any]]:
    cleaned = ANSI_RE.sub("", raw_text or "").strip()
    if not cleaned:
        return []

    if cleaned.startswith("[") or cleaned.startswith("{"):
        try:
            parsed = json.loads(cleaned)
            items = parsed.get("models", []) if isinstance(parsed, dict) else parsed
            if isinstance(items, list):
                return _extract_model_list_items(items, "google_oauth")
        except Exception:
            pass

    models: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line or GLOG_RE.match(line):
            continue
        if set(line) <= {"-", "=", "_", " "}:
            continue
        upper = line.upper()
        if upper.startswith("MODEL ID") or upper.startswith("AVAILABLE MODELS") or upper.startswith("USAGE:"):
            continue
        cols = re.split(r"\s{2,}|\t+", line)
        slug = cols[0].strip() if cols else ""
        if not slug or " " in slug or slug in seen:
            continue
        seen.add(slug)
        name = cols[1].strip() if len(cols) > 1 and cols[1].strip() else slug
        models.append({"id": f"google_oauth:{slug}", "slug": slug, "name": name, "provider": "google_oauth"})
    return models


def _login_session_info(provider: str) -> dict[str, Any]:
    with _login_lock:
        sess = _login_sessions.get(provider)
        if not sess:
            return {"login_in_progress": False, "auth_url": None, "login_detail": None}
        thread = sess.get("thread")
        if thread is not None:
            if thread.is_alive():
                return {
                    "login_in_progress": True,
                    "auth_url": sess.get("auth_url"),
                    "login_detail": sess.get("login_detail") or "Waiting for browser OAuth completion...",
                }
            _login_sessions.pop(provider, None)
            return {
                "login_in_progress": False,
                "auth_url": sess.get("auth_url"),
                "login_detail": sess.get("login_detail"),
            }
        proc: subprocess.Popen[str] = sess["proc"]
        rc = proc.poll()
        if rc is not None:
            _login_sessions.pop(provider, None)
            if rc == 0:
                invalidate_model_cache()
            tail = " | ".join(sess["output_lines"][-3:])
            return {"login_in_progress": False, "auth_url": sess.get("auth_url"), "login_detail": tail or None}
        return {
            "login_in_progress": True,
            "auth_url": sess.get("auth_url"),
            "login_detail": " | ".join(sess["output_lines"][-2:]) or "Waiting for browser OAuth completion...",
        }


def generate_pkce_pair() -> tuple[str, str]:
    """Generate a PKCE (code_verifier, code_challenge) pair using S256."""
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def exchange_openrouter_code(code: str, code_verifier: str, timeout_s: float = 15.0) -> str:
    """Exchange an OpenRouter OAuth PKCE authorization code for a user API key."""
    data = _http_json(
        "https://openrouter.ai/api/v1/auth/keys",
        method="POST",
        payload={
            "code": code,
            "code_verifier": code_verifier,
            "code_challenge_method": "S256",
        },
        timeout_s=timeout_s,
    )
    key = str(data.get("key") or "").strip()
    if not key:
        raise RuntimeError("OpenRouter OAuth response did not include an API key.")
    return key


def login_openrouter_pkce(
    env_path: Path,
    timeout_s: float = 120.0,
    open_browser: bool = True,
    on_url: Callable[[str], None] | None = None,
    stop_event: threading.Event | None = None,
) -> str:
    """Run OpenRouter PKCE browser OAuth via a local 127.0.0.1 callback listener and save the key."""
    verifier, challenge = generate_pkce_pair()
    result: dict[str, str] = {}
    done = threading.Event()

    class _CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/callback":
                self.send_response(204)
                self.end_headers()
                return
            params = urllib.parse.parse_qs(parsed.query)
            code = (params.get("code") or [""])[0].strip()
            err = (params.get("error") or params.get("error_description") or [""])[0].strip()
            if code:
                result["code"] = code
                body = (
                    "<html><body style='font-family:monospace;background:#141414;color:#eae6df;padding:24px;'>"
                    "<h3>OpenRouter connected to Vela.</h3>"
                    "<p>You can close this tab and return to Vela.</p>"
                    "</body></html>"
                )
                status = 200
            else:
                result["error"] = err or "Missing authorization code in callback."
                body = (
                    "<html><body style='font-family:monospace;background:#141414;color:#b3524a;padding:24px;'>"
                    f"<h3>OpenRouter sign-in failed</h3><p>{html.escape(result['error'])}</p>"
                    "</body></html>"
                )
                status = 400
            raw = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            done.set()

        def log_message(self, format: str, *args: Any) -> None:
            return

    class _LoopbackServer(HTTPServer):
        allow_reuse_address = False

    server = _LoopbackServer(("127.0.0.1", 0), _CallbackHandler)
    server.timeout = 0.5
    port = server.server_address[1]
    callback_url = f"http://127.0.0.1:{port}/callback"
    auth_url = (
        "https://openrouter.ai/auth?"
        + urllib.parse.urlencode(
            {
                "callback_url": callback_url,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
    )

    try:
        if on_url is not None:
            on_url(auth_url)
        if open_browser:
            webbrowser.open(auth_url)

        deadline = time.monotonic() + timeout_s
        while not done.is_set() and time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("OpenRouter OAuth sign-in cancelled.")
            server.handle_request()
    finally:
        server.server_close()

    if "error" in result:
        raise RuntimeError(f"OpenRouter OAuth error: {result['error']}")
    code = result.get("code", "")
    if not code:
        raise TimeoutError(f"Timed out after {int(timeout_s)}s waiting for OpenRouter browser sign-in.")

    key = exchange_openrouter_code(code, verifier)
    write_env_keys(env_path, {"OPENROUTER_API_KEY": key})
    invalidate_model_cache()
    return key


def run_interactive_cli_login(provider: str) -> int:
    """Run Codex or AGY CLI login attached to the current interactive terminal."""
    if provider == "chatgpt_oauth":
        bin_path = find_codex_bin()
    elif provider == "google_oauth":
        bin_path = find_agy_bin()
    else:
        raise ValueError(f"Unsupported CLI OAuth provider: {provider}")
    if not bin_path:
        raise RuntimeError(f"CLI binary for {provider} was not found on PATH.")
    res = subprocess.run([bin_path, "login"])
    invalidate_model_cache()
    return int(res.returncode)


def _reader_thread(provider: str, proc: subprocess.Popen[str], sess: dict[str, Any]) -> None:
    try:
        if proc.stdout is None:
            return
        for raw_line in proc.stdout:
            line = ANSI_RE.sub("", raw_line).strip()
            if not line:
                continue
            with _login_lock:
                sess["output_lines"].append(line)
                if len(sess["output_lines"]) > 40:
                    sess["output_lines"] = sess["output_lines"][-40:]
                match = URL_RE.search(line)
                if match and not sess.get("auth_url"):
                    sess["auth_url"] = match.group(0).rstrip(".,)")
    except Exception:
        pass


def _terminate_login_session(sess: dict[str, Any] | None) -> None:
    if not sess:
        return
    stop_event = sess.get("stop_event")
    if stop_event is not None:
        stop_event.set()
    proc = sess.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass


def start_oauth_login(provider: str, env_path: Path | None = None) -> dict[str, Any]:
    if provider == "openrouter":
        target_env = env_path or (BASE_DIR / ".env")
        stop_event = threading.Event()
        url_ready = threading.Event()
        with _login_lock:
            _terminate_login_session(_login_sessions.pop("openrouter", None))
            sess: dict[str, Any] = {
                "started_at": time.time(),
                "auth_url": None,
                "login_detail": "Starting OpenRouter PKCE browser sign-in...",
                "stop_event": stop_event,
            }
            _login_sessions["openrouter"] = sess

        def _on_url(url: str) -> None:
            with _login_lock:
                sess["auth_url"] = url
                sess["login_detail"] = "Waiting for OpenRouter browser authorization..."
            url_ready.set()

        def _worker() -> None:
            try:
                login_openrouter_pkce(target_env, timeout_s=120.0, open_browser=True, on_url=_on_url, stop_event=stop_event)
                with _login_lock:
                    sess["login_detail"] = "OpenRouter connected."
            except Exception as exc:
                with _login_lock:
                    sess["login_detail"] = str(exc)
            finally:
                url_ready.set()

        t = threading.Thread(target=_worker, daemon=True)
        with _login_lock:
            sess["thread"] = t
        t.start()
        url_ready.wait(timeout=1.0)
        return _login_session_info("openrouter")

    if provider == "chatgpt_oauth":
        bin_path = find_codex_bin()
        cmd = [bin_path, "login"] if bin_path else []
    elif provider == "google_oauth":
        bin_path = find_agy_bin()
        cmd = [bin_path, "login"] if bin_path else []
    else:
        raise ValueError(f"Unsupported OAuth provider: {provider}")

    if not bin_path or not cmd:
        raise RuntimeError(f"CLI binary for {provider} was not found on PATH.")

    with _login_lock:
        _terminate_login_session(_login_sessions.pop(provider, None))

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )
        sess = {
            "proc": proc,
            "started_at": time.time(),
            "output_lines": [],
            "auth_url": None,
        }
        _login_sessions[provider] = sess
        t = threading.Thread(target=_reader_thread, args=(provider, proc, sess), daemon=True)
        t.start()

    invalidate_model_cache()
    time.sleep(0.35)
    return _login_session_info(provider)


def logout_oauth(provider: str, env_path: Path | None = None) -> dict[str, Any]:
    with _login_lock:
        _terminate_login_session(_login_sessions.pop(provider, None))

    if provider == "openrouter":
        write_env_keys(env_path or (BASE_DIR / ".env"), {"OPENROUTER_API_KEY": "__CLEAR__"})
        invalidate_model_cache()
        return {"ok": True}

    if provider == "openai_compat":
        write_env_keys(
            env_path or (BASE_DIR / ".env"),
            {"OPENAI_COMPAT_BASE_URL": "__CLEAR__", "OPENAI_COMPAT_API_KEY": "__CLEAR__"},
        )
        invalidate_model_cache()
        return {"ok": True}

    if provider == "chatgpt_oauth":
        bin_path = find_codex_bin()
        cmd = [bin_path, "logout"] if bin_path else []
    elif provider == "google_oauth":
        bin_path = find_agy_bin()
        cmd = [bin_path, "logout"] if bin_path else []
    else:
        raise ValueError(f"Unsupported OAuth provider: {provider}")

    if bin_path and cmd:
        _run_cli(cmd, timeout_s=10.0)
    invalidate_model_cache()
    return {"ok": True}


def _check_chatgpt_oauth_status() -> dict[str, Any]:
    bin_path = find_codex_bin()
    sess = _login_session_info("chatgpt_oauth")
    auth_file = Path.home() / ".codex" / "auth.json"
    if not bin_path:
        return {
            "id": "chatgpt_oauth",
            "label": "ChatGPT OAuth (Codex)",
            "kind": "oauth",
            "installed": False,
            "authenticated": False,
            "detail": "Codex CLI not found.",
            **sess,
        }
    try:
        res = _run_cli([bin_path, "login", "status"], timeout_s=8.0)
        msg = ANSI_RE.sub("", (res.stdout or "") + "\n" + (res.stderr or "")).strip()
        authed = res.returncode == 0
        if not authed and auth_file.exists() and "not logged in" not in msg.lower():
            authed = True
        detail = msg.splitlines()[0] if msg else ("Signed in via Codex OAuth" if authed else "Not signed in")
    except Exception as exc:
        authed = auth_file.exists()
        detail = str(exc)

    return {
        "id": "chatgpt_oauth",
        "label": "ChatGPT OAuth (Codex)",
        "kind": "oauth",
        "installed": True,
        "authenticated": authed,
        "detail": detail,
        **sess,
    }


def _check_google_oauth_status() -> dict[str, Any]:
    bin_path = find_agy_bin()
    sess = _login_session_info("google_oauth")
    if not bin_path:
        return {
            "id": "google_oauth",
            "label": "Google Gemini OAuth (AGY)",
            "kind": "oauth",
            "installed": False,
            "authenticated": False,
            "detail": "AGY CLI not found.",
            **sess,
        }
    try:
        res = _run_cli([bin_path, "login", "--status"], timeout_s=8.0)
        combined = ANSI_RE.sub("", (res.stdout or "") + "\n" + (res.stderr or ""))
        lines = [ln.strip() for ln in combined.splitlines() if ln.strip() and not GLOG_RE.match(ln.strip())]
        authed = res.returncode == 0
        detail = lines[0] if lines else ("Signed in with Google account" if authed else "Not signed in")
    except Exception as exc:
        authed = False
        detail = str(exc)

    return {
        "id": "google_oauth",
        "label": "Google Gemini OAuth (AGY)",
        "kind": "oauth",
        "installed": True,
        "authenticated": authed,
        "detail": detail,
        **sess,
    }


def get_all_provider_statuses(env_path: Path) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_codex = pool.submit(_check_chatgpt_oauth_status)
        f_agy = pool.submit(_check_google_oauth_status)
        codex_status = f_codex.result()
        agy_status = f_agy.result()

    api_specs = [
        ("openrouter", "OpenRouter API Key", "OPENROUTER_API_KEY"),
        ("openai_api", "OpenAI API Key", "OPENAI_API_KEY"),
        ("gemini_api", "Gemini API Key", "GEMINI_API_KEY"),
        ("anthropic_api", "Anthropic API Key", "ANTHROPIC_API_KEY"),
    ]
    statuses = [codex_status, agy_status]
    env_dict = read_env_dict(env_path)
    for pid, label, key_name in api_specs:
        in_file = bool(env_dict.get(key_name))
        in_env = bool(os.environ.get(key_name, "").strip())
        has_key = in_file or in_env
        source = ".env" if in_file else ("environment" if in_env else "")
        detail = f"{key_name} configured ({source})" if has_key else f"{key_name} not set"
        sess = _login_session_info(pid) if pid == "openrouter" else {"login_in_progress": False, "auth_url": None, "login_detail": None}
        statuses.append({
            "id": pid,
            "label": label,
            "kind": "api_key",
            "installed": True,
            "authenticated": has_key,
            "detail": detail,
            **sess,
        })
    compat_url = (env_dict.get("OPENAI_COMPAT_BASE_URL") or os.environ.get("OPENAI_COMPAT_BASE_URL") or "").strip()
    statuses.append({
        "id": "openai_compat",
        "label": "OpenAI-Compatible API",
        "kind": "api_key",
        "installed": True,
        "authenticated": bool(compat_url),
        "detail": compat_url if compat_url else "OPENAI_COMPAT_BASE_URL not set",
        "login_in_progress": False,
        "auth_url": None,
        "login_detail": None,
    })
    return statuses


def _query_codex_app_server_models(bin_path: str, timeout_s: float = 5.0) -> list[dict[str, Any]]:
    proc = subprocess.Popen(
        [bin_path, "app-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW,
    )
    q: queue.Queue[str | None] = queue.Queue()

    def _pump() -> None:
        try:
            if proc.stdout:
                for line in proc.stdout:
                    q.put(line)
        finally:
            q.put(None)

    threading.Thread(target=_pump, daemon=True).start()
    try:
        if proc.stdin is None:
            return []
        req1 = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "vela", "version": "1.0"}}})
        notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        req2 = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "model/list", "params": {}})
        proc.stdin.write(req1 + "\n" + notif + "\n" + req2 + "\n")
        proc.stdin.flush()

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rem = max(0.05, deadline - time.monotonic())
            try:
                line = q.get(timeout=rem)
            except queue.Empty:
                break
            if line is None:
                break
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if msg.get("id") == 2 and "result" in msg:
                result = msg["result"]
                items = result.get("data") or result.get("models") or []
                if isinstance(items, list):
                    return _extract_model_list_items(items, "chatgpt_oauth")
    except Exception:
        return []
    finally:
        try:
            proc.kill()
        except OSError:
            pass
    return []


def _read_codex_config_model(config_path: Path) -> list[dict[str, Any]]:
    if not config_path.exists():
        return []
    try:
        txt = config_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    match = re.search(r'^\s*model\s*=\s*["\']([^"\']+)["\']', txt, re.MULTILINE)
    if not match:
        return []
    slug = match.group(1).strip()
    return [{"id": f"chatgpt_oauth:{slug}", "slug": slug, "name": slug, "provider": "chatgpt_oauth"}]


def _fetch_chatgpt_oauth_models() -> list[dict[str, Any]]:
    bin_path = find_codex_bin()
    codex_dir = Path.home() / ".codex"
    cache_path = codex_dir / "models_cache.json"

    models = parse_codex_models_cache(cache_path)
    if bin_path:
        live_models = _query_codex_app_server_models(bin_path, timeout_s=5.0)
        if live_models:
            seen = {m["id"] for m in live_models}
            for m in models:
                if m["id"] not in seen:
                    live_models.append(m)
            models = live_models

    if not models:
        models = _read_codex_config_model(codex_dir / "config.toml")
    return models


def _fetch_google_oauth_models() -> list[dict[str, Any]]:
    bin_path = find_agy_bin()
    if not bin_path:
        raise RuntimeError("AGY CLI not found.")
    res_json = _run_cli([bin_path, "--output-format", "json", "models"], timeout_s=10.0)
    if res_json.returncode == 0 and res_json.stdout.strip():
        parsed = parse_agy_models_output(res_json.stdout)
        if parsed:
            return parsed

    res_txt = _run_cli([bin_path, "models"], timeout_s=10.0)
    combined = (res_txt.stdout or "") + "\n" + (res_txt.stderr or "")
    parsed = parse_agy_models_output(combined)
    if parsed:
        return parsed
    if res_txt.returncode != 0:
        raise RuntimeError(ANSI_RE.sub("", combined).strip()[:240] or "Failed to list AGY models")
    return []


def _fetch_openrouter_models(env_path: Path) -> list[dict[str, Any]]:
    key = _resolve_key(env_path, "OPENROUTER_API_KEY")
    data = _http_json("https://openrouter.ai/api/v1/models", headers={"Authorization": f"Bearer {key}"})
    items = data.get("data") or []
    return _extract_model_list_items(items, "openrouter")


def _fetch_openai_api_models(env_path: Path) -> list[dict[str, Any]]:
    key = _resolve_key(env_path, "OPENAI_API_KEY")
    data = _http_json("https://api.openai.com/v1/models", headers={"Authorization": f"Bearer {key}"})
    skip_tokens = ("whisper", "tts", "dall-e", "embedding", "moderation", "babbage", "davinci", "transcribe", "audio", "realtime")
    filtered = []
    for item in data.get("data") or []:
        mid = str(item.get("id") or "")
        if mid and not any(tok in mid.lower() for tok in skip_tokens):
            filtered.append({"id": mid, "name": mid})
    return sorted(_extract_model_list_items(filtered, "openai_api"), key=lambda x: x["slug"])


def _fetch_gemini_api_models(env_path: Path) -> list[dict[str, Any]]:
    key = _resolve_key(env_path, "GEMINI_API_KEY")
    data = _http_json(f"https://generativelanguage.googleapis.com/v1beta/models?key={key}&pageSize=200")
    filtered = []
    for item in data.get("models") or []:
        methods = item.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(item.get("name") or "")
        slug = raw_name[7:] if raw_name.startswith("models/") else raw_name
        display = str(item.get("displayName") or slug)
        if slug:
            filtered.append({"id": slug, "name": display})
    return _extract_model_list_items(filtered, "gemini_api")


def _fetch_anthropic_api_models(env_path: Path) -> list[dict[str, Any]]:
    key = _resolve_key(env_path, "ANTHROPIC_API_KEY")
    data = _http_json(
        "https://api.anthropic.com/v1/models?limit=100",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
    )
    items = data.get("data") or []
    return _extract_model_list_items(items, "anthropic_api")


def _compat_endpoints(base_url: str) -> tuple[str, str]:
    """Normalize an OpenAI-compatible base URL into (chat_completions_url, models_url)."""
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise RuntimeError("OPENAI_COMPAT_BASE_URL is not configured.")
    suffix = "/chat/completions"
    if base.lower().endswith(suffix):
        chat_url = base
        models_url = base[: -len(suffix)] + "/models"
    else:
        chat_url = base + suffix
        models_url = base + "/models"
    return chat_url, models_url


def _fetch_openai_compat_models(env_path: Path) -> list[dict[str, Any]]:
    base_url = _resolve_key(env_path, "OPENAI_COMPAT_BASE_URL")
    if not base_url:
        return []
    key = _resolve_key(env_path, "OPENAI_COMPAT_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    try:
        _, models_url = _compat_endpoints(base_url)
        data = _http_json(models_url, headers=headers)
        if isinstance(data, dict):
            items = data.get("data") or []
        elif isinstance(data, list):
            items = data
        else:
            items = []
        return _extract_model_list_items(items, "openai_compat")
    except Exception:
        return []


def _provider_fingerprint(pid: str, env_path: Path) -> str:
    if pid == "chatgpt_oauth":
        auth = Path.home() / ".codex" / "auth.json"
        return str(auth.stat().st_mtime) if auth.exists() else "none"
    if pid == "google_oauth":
        return "oauth"
    if pid == "openai_compat":
        base_url = _resolve_key(env_path, "OPENAI_COMPAT_BASE_URL")
        key = _resolve_key(env_path, "OPENAI_COMPAT_API_KEY")
        return str(hash((base_url, key)))
    key_map = {
        "openrouter": "OPENROUTER_API_KEY",
        "openai_api": "OPENAI_API_KEY",
        "gemini_api": "GEMINI_API_KEY",
        "anthropic_api": "ANTHROPIC_API_KEY",
    }
    key = _resolve_key(env_path, key_map.get(pid, ""))
    return str(hash(key))


def discover_all_models(env_path: Path, force_refresh: bool = False) -> dict[str, Any]:
    """Discover supported models in parallel across all authenticated OAuth & API-key providers."""
    statuses = get_all_provider_statuses(env_path)
    fetchers = {
        "chatgpt_oauth": _fetch_chatgpt_oauth_models,
        "google_oauth": _fetch_google_oauth_models,
        "openrouter": lambda: _fetch_openrouter_models(env_path),
        "openai_api": lambda: _fetch_openai_api_models(env_path),
        "gemini_api": lambda: _fetch_gemini_api_models(env_path),
        "anthropic_api": lambda: _fetch_anthropic_api_models(env_path),
        "openai_compat": lambda: _fetch_openai_compat_models(env_path),
    }

    now = time.monotonic()

    def _load_one(st: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        pid = st["id"]
        if not st.get("authenticated"):
            return ({**st, "count": 0, "error": None}, [])
        fp = _provider_fingerprint(pid, env_path)
        if not force_refresh:
            with _cache_lock:
                cached = _model_cache.get(pid)
                if cached and (now - cached[0]) < CACHE_TTL_SECONDS and cached[1] == fp:
                    return ({**st, "count": len(cached[2]), "error": None}, list(cached[2]))
        try:
            models = fetchers[pid]()
            with _cache_lock:
                _model_cache[pid] = (time.monotonic(), fp, list(models))
            return ({**st, "count": len(models), "error": None}, models)
        except Exception as exc:
            return ({**st, "count": 0, "error": str(exc)}, [])

    with ThreadPoolExecutor(max_workers=7) as pool:
        results = list(pool.map(_load_one, statuses))

    provider_summaries = [r[0] for r in results]
    all_models: list[dict[str, Any]] = []
    for _, mods in results:
        all_models.extend(mods)

    return {"providers": provider_summaries, "models": all_models}


def _call_chatgpt_oauth(slug: str, prompt: str) -> str:
    bin_path = find_codex_bin()
    if not bin_path:
        raise RuntimeError("Codex CLI not found.")
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        res = _run_cli(
            [bin_path, "exec", "--skip-git-repo-check", "-s", "danger-full-access", "-m", slug, "-o", str(out_path), prompt],
            timeout_s=60.0,
        )
        reply = out_path.read_text(encoding="utf-8", errors="replace").strip() if out_path.exists() else ""
        if not reply:
            reply = ANSI_RE.sub("", res.stdout or "").strip()
        if res.returncode != 0 and not reply:
            err = ANSI_RE.sub("", res.stderr or res.stdout or "").strip()
            raise RuntimeError(err[:300] or f"codex exec failed with exit code {res.returncode}")
        return reply
    finally:
        try:
            out_path.unlink()
        except OSError:
            pass


def _call_google_oauth(slug: str, prompt: str) -> str:
    bin_path = find_agy_bin()
    if not bin_path:
        raise RuntimeError("AGY CLI not found.")
    res = _run_cli(
        [bin_path, "--disable-slash-commands", "--dangerously-skip-permissions", "--model", slug, "-p", prompt],
        timeout_s=60.0,
    )
    reply = ANSI_RE.sub("", res.stdout or "").strip()
    if res.returncode != 0 and not reply:
        err = ANSI_RE.sub("", res.stderr or "").strip()
        raise RuntimeError(err[:300] or f"agy -p failed with exit code {res.returncode}")
    return reply


def _normalize_chat_messages(
    prompt_or_messages: str | list[dict[str, str]],
    system_prompt: str = "",
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if system_prompt.strip():
        out.append({"role": "system", "content": system_prompt.strip()})
    if isinstance(prompt_or_messages, str):
        out.append({"role": "user", "content": prompt_or_messages.strip()})
        return out
    for msg in prompt_or_messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system" and system_prompt.strip():
            continue
        out.append({"role": role, "content": content})
    return out


def validate_image_path(path: Path | str, *, cwd: Path | None = None) -> dict[str, str]:
    """Validate an image attachment path and return lightweight {path, mime} metadata."""
    raw = Path(path).expanduser()
    resolved = (Path(cwd) / raw).resolve() if (cwd is not None and not raw.is_absolute()) else raw.resolve()
    if not resolved.is_file():
        raise ValueError(f"Image file not found: {resolved}")
    size = resolved.stat().st_size
    if size <= 0:
        raise ValueError(f"Image file is empty (0 bytes): {resolved}")
    if size > MAX_IMAGE_BYTES:
        size_mb = size / (1024 * 1024)
        raise ValueError(f"Image file exceeds 20 MB limit ({size_mb:.1f} MB): {resolved}")
    mime = mimetypes.guess_type(str(resolved))[0]
    if mime not in SUPPORTED_IMAGE_MIMES:
        mime = _IMAGE_EXT_MIMES.get(resolved.suffix.lower())
    if mime not in SUPPORTED_IMAGE_MIMES:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_MIMES))
        raise ValueError(f"Unsupported image format for {resolved.name}. Supported formats: {supported}")
    return {"path": str(resolved), "mime": mime}


def load_image_attachment(path: Path | str, *, cwd: Path | None = None) -> dict[str, str]:
    """Validate and base64-encode an image attachment lazily for provider API requests."""
    info = validate_image_path(path, cwd=cwd)
    b64 = base64.b64encode(Path(info["path"]).read_bytes()).decode("ascii")
    return {"path": info["path"], "mime": info["mime"], "data_b64": b64}


def _load_message_images(msg: dict[str, Any]) -> list[dict[str, str]]:
    raw_imgs = msg.get("images")
    if not isinstance(raw_imgs, list) or not raw_imgs:
        return []
    loaded: list[dict[str, str]] = []
    for img in raw_imgs:
        if isinstance(img, dict) and isinstance(img.get("path"), str) and img["path"].strip():
            loaded.append(load_image_attachment(img["path"]))
    return loaded


def _format_image_notes(msg: dict[str, Any]) -> list[str]:
    raw_imgs = msg.get("images")
    if not isinstance(raw_imgs, list) or not raw_imgs:
        return []
    notes: list[str] = []
    for img in raw_imgs:
        if isinstance(img, dict) and isinstance(img.get("path"), str) and img["path"].strip():
            notes.append(f"[attached image: {img['path']}]")
    return notes


def format_messages_for_cli(messages: list[dict[str, Any]], system_prompt: str = "") -> str:
    """Format conversation history into a clean prompt string for CLI-backed OAuth models."""
    cleaned: list[tuple[str, str]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user").strip().lower()
        content = str(m.get("content") or "").strip()
        if role == "tool":
            tname = str(m.get("name") or "bash")
            cleaned.append((f"Tool ({tname})", content or "[empty]"))
            continue
        if role == "assistant" and m.get("tool_calls"):
            pieces: list[str] = []
            if content:
                pieces.append(content)
            for tc in m["tool_calls"]:
                if isinstance(tc, dict):
                    tc_name = str(tc.get("name") or "tool")
                    tc_args = tc.get("arguments")
                    args_str = tc_args if isinstance(tc_args, str) else json.dumps(tc_args, ensure_ascii=False)
                    pieces.append(f"[tool_call {tc_name}: {args_str}]")
            if pieces:
                cleaned.append(("Assistant", "\n".join(pieces)))
            continue
        if role == "user":
            img_notes = _format_image_notes(m)
            if img_notes:
                content = "\n".join([c for c in (content, *img_notes) if c])
        if not content:
            continue
        label = "User" if role == "user" else ("Assistant" if role == "assistant" else role.capitalize())
        cleaned.append((label, content))
    if not system_prompt.strip() and len(cleaned) == 1 and cleaned[0][0] == "User":
        return cleaned[0][1]
    parts: list[str] = []
    if system_prompt.strip():
        parts.append(system_prompt.strip())
    for label, content in cleaned:
        parts.append(f"{label}: {content}")
    return "\n\n".join(parts)


def _call_openrouter_api(
    slug: str,
    prompt_or_messages: str | list[dict[str, str]],
    env_path: Path,
    system_prompt: str = "",
) -> str:
    key = _resolve_key(env_path, "OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not configured.")
    msgs = _normalize_chat_messages(prompt_or_messages, system_prompt=system_prompt)
    _usage_tls.last = None
    data = _http_json(
        "https://openrouter.ai/api/v1/chat/completions",
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "HTTP-Referer": "https://localhost",
            "X-Title": "Vela CLI",
        },
        payload={"model": slug, "messages": msgs},
        timeout_s=60.0,
    )
    usage = data.get("usage") or {}
    if isinstance(usage, dict) and usage:
        tok = usage.get("total_tokens")
        cost = usage.get("cost")
        _usage_tls.last = {
            "tokens": int(tok) if tok is not None else None,
            "usd": float(cost) if cost is not None else None,
        }
    return str(data["choices"][0]["message"]["content"]).strip()


def _call_openai_api(
    slug: str,
    prompt_or_messages: str | list[dict[str, str]],
    env_path: Path,
    system_prompt: str = "",
) -> str:
    key = _resolve_key(env_path, "OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    msgs = _normalize_chat_messages(prompt_or_messages, system_prompt=system_prompt)
    _usage_tls.last = None
    data = _http_json(
        "https://api.openai.com/v1/chat/completions",
        method="POST",
        headers={"Authorization": f"Bearer {key}"},
        payload={"model": slug, "messages": msgs},
        timeout_s=60.0,
    )
    usage = data.get("usage") or {}
    if isinstance(usage, dict) and usage.get("total_tokens") is not None:
        _usage_tls.last = {"tokens": int(usage["total_tokens"]), "usd": None}
    return str(data["choices"][0]["message"]["content"]).strip()


def _call_gemini_api(
    slug: str,
    prompt_or_messages: str | list[dict[str, str]],
    env_path: Path,
    system_prompt: str = "",
) -> str:
    key = _resolve_key(env_path, "GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    raw_msgs = [{"role": "user", "content": prompt_or_messages}] if isinstance(prompt_or_messages, str) else prompt_or_messages
    sys_parts = [system_prompt.strip()] if system_prompt.strip() else []
    contents: list[dict[str, Any]] = []
    for msg in raw_msgs:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            if not system_prompt.strip():
                sys_parts.append(content)
            continue
        gem_role = "model" if role == "assistant" else "user"
        contents.append({"role": gem_role, "parts": [{"text": content}]})
    payload: dict[str, Any] = {"contents": contents}
    if sys_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
    _usage_tls.last = None
    data = _http_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{slug}:generateContent?key={key}",
        method="POST",
        payload=payload,
        timeout_s=60.0,
    )
    um = data.get("usageMetadata") or {}
    if isinstance(um, dict) and um.get("totalTokenCount") is not None:
        _usage_tls.last = {"tokens": int(um["totalTokenCount"]), "usd": None}
    parts = data["candidates"][0]["content"]["parts"]
    return "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()


def _call_anthropic_api(
    slug: str,
    prompt_or_messages: str | list[dict[str, str]],
    env_path: Path,
    system_prompt: str = "",
) -> str:
    key = _resolve_key(env_path, "ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
    raw_msgs = [{"role": "user", "content": prompt_or_messages}] if isinstance(prompt_or_messages, str) else prompt_or_messages
    sys_parts = [system_prompt.strip()] if system_prompt.strip() else []
    api_msgs: list[dict[str, str]] = []
    for msg in raw_msgs:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            if not system_prompt.strip():
                sys_parts.append(content)
            continue
        api_msgs.append({"role": "assistant" if role == "assistant" else "user", "content": content})
    payload: dict[str, Any] = {"model": slug, "max_tokens": 1024, "messages": api_msgs}
    if sys_parts:
        payload["system"] = "\n\n".join(sys_parts)
    _usage_tls.last = None
    data = _http_json(
        "https://api.anthropic.com/v1/messages",
        method="POST",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        payload=payload,
        timeout_s=60.0,
    )
    usage = data.get("usage") or {}
    if isinstance(usage, dict) and usage:
        tot = int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)
        if tot > 0:
            _usage_tls.last = {"tokens": tot, "usd": None}
    blocks = data.get("content") or []
    return "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text").strip()


def _call_openai_compat_api(
    slug: str,
    prompt_or_messages: str | list[dict[str, str]],
    env_path: Path,
    system_prompt: str = "",
) -> str:
    base_url = _resolve_key(env_path, "OPENAI_COMPAT_BASE_URL")
    chat_url, _ = _compat_endpoints(base_url)
    key = _resolve_key(env_path, "OPENAI_COMPAT_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else None
    msgs = _normalize_chat_messages(prompt_or_messages, system_prompt=system_prompt)
    _usage_tls.last = None
    data = _http_json(
        chat_url,
        method="POST",
        headers=headers,
        payload={"model": slug, "messages": msgs},
        timeout_s=60.0,
    )
    usage = data.get("usage") or {}
    if isinstance(usage, dict) and usage.get("total_tokens") is not None:
        _usage_tls.last = {"tokens": int(usage["total_tokens"]), "usd": None}
    return str(data["choices"][0]["message"]["content"]).strip()


def _resolve_provider_and_slug(model_spec: str, env_path: Path) -> tuple[str, str]:
    spec = model_spec.strip()
    known = {
        "chatgpt_oauth",
        "google_oauth",
        "openrouter",
        "openai_api",
        "gemini_api",
        "anthropic_api",
        "openai_compat",
    }
    if ":" in spec:
        prefix, slug = spec.split(":", 1)
        if prefix in known and slug:
            return prefix, slug

    statuses = {s["id"]: s for s in get_all_provider_statuses(env_path)}
    low = spec.lower()

    # Map legacy config.json slugs like google/gemini-4-neon or openai/gpt-6.3-astra to active OAuth first.
    if low.startswith("google/"):
        bare = spec.split("/", 1)[1]
        if statuses.get("google_oauth", {}).get("authenticated"):
            mapped = LEGACY_GOOGLE_OAUTH_SLUGS.get(bare.lower(), bare)
            return "google_oauth", mapped
    if low.startswith("openai/"):
        bare = spec.split("/", 1)[1]
        if statuses.get("chatgpt_oauth", {}).get("authenticated"):
            return "chatgpt_oauth", bare

    if "gemini" in low or low in LEGACY_GOOGLE_OAUTH_SLUGS:
        if statuses.get("google_oauth", {}).get("authenticated"):
            return "google_oauth", LEGACY_GOOGLE_OAUTH_SLUGS.get(low, spec)
    if low.startswith("gpt-") or "codex" in low:
        if statuses.get("chatgpt_oauth", {}).get("authenticated"):
            return "chatgpt_oauth", spec

    if _resolve_key(env_path, "OPENROUTER_API_KEY"):
        return "openrouter", spec
    if "gemini" in low and _resolve_key(env_path, "GEMINI_API_KEY"):
        return "gemini_api", spec
    if statuses.get("chatgpt_oauth", {}).get("authenticated"):
        return "chatgpt_oauth", spec
    if _resolve_key(env_path, "OPENAI_API_KEY"):
        return "openai_api", spec
    if _resolve_key(env_path, "ANTHROPIC_API_KEY"):
        return "anthropic_api", spec
    if _resolve_key(env_path, "OPENAI_COMPAT_BASE_URL"):
        return "openai_compat", spec
    raise RuntimeError(f"No active credential found for model '{model_spec}'. Connect OAuth or add an API key in Settings.")


def call_model_messages(
    model_spec: str,
    messages: list[dict[str, str]],
    env_path: Path,
    system_prompt: str = "",
) -> dict[str, Any]:
    """Send a multi-turn conversation to the requested <provider>:<slug> model."""
    provider, slug = _resolve_provider_and_slug(model_spec, env_path)
    t0 = time.monotonic()

    _usage_tls.last = None
    if provider == "chatgpt_oauth":
        reply = _call_chatgpt_oauth(slug, format_messages_for_cli(messages, system_prompt))
    elif provider == "google_oauth":
        reply = _call_google_oauth(slug, format_messages_for_cli(messages, system_prompt))
    elif provider == "openrouter":
        reply = _call_openrouter_api(slug, messages, env_path, system_prompt=system_prompt)
    elif provider == "openai_api":
        reply = _call_openai_api(slug, messages, env_path, system_prompt=system_prompt)
    elif provider == "gemini_api":
        reply = _call_gemini_api(slug, messages, env_path, system_prompt=system_prompt)
    elif provider == "anthropic_api":
        reply = _call_anthropic_api(slug, messages, env_path, system_prompt=system_prompt)
    elif provider == "openai_compat":
        reply = _call_openai_compat_api(slug, messages, env_path, system_prompt=system_prompt)
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    billing = "oauth" if provider in ("chatgpt_oauth", "google_oauth") else "api_key"
    api_usage = getattr(_usage_tls, "last", None) or {}
    _usage_tls.last = None
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return {
        "ok": True,
        "provider": provider,
        "model": f"{provider}:{slug}",
        "reply": reply,
        "elapsed_ms": elapsed_ms,
        "billing": billing,
        "tokens": api_usage.get("tokens"),
        "usd": 0.0 if billing == "oauth" else api_usage.get("usd"),
    }


def call_model(model_spec: str, prompt: str, env_path: Path, system_prompt: str = "") -> dict[str, Any]:
    """Send a single prompt to the requested <provider>:<slug> model and return the response."""
    return call_model_messages(
        model_spec,
        [{"role": "user", "content": prompt.strip()}],
        env_path,
        system_prompt=system_prompt,
    )


_SHELL_WRAPPER_RE = re.compile(
    r'^(?:"[^"]*(?:powershell|pwsh|cmd)\.exe"|[^\s"]*(?:powershell|pwsh|cmd)(?:\.exe)?)\s+(?:-NoProfile\s+)?(?:-Command|-c|/c)\s+(.+)$',
    re.IGNORECASE | re.DOTALL,
)


def _clean_shell_command(cmd: str) -> str:
    """Strip outer Windows PowerShell / cmd.exe wrapper quotes for clean trace display."""
    text = (cmd or "").strip()
    m = _SHELL_WRAPPER_RE.match(text)
    if m:
        inner = m.group(1).strip()
        if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in ("'", '"'):
            inner = inner[1:-1]
        return inner.strip()
    return text


def _extract_error_message(err: Any) -> str:
    """Extract a concise human-readable message from a provider error payload."""
    if not err:
        return ""
    if isinstance(err, str):
        return err.strip()
    if isinstance(err, dict):
        for key in ("message", "error", "detail", "reason", "status"):
            val = err.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                nested = _extract_error_message(val)
                if nested:
                    return nested
        return json.dumps(err, ensure_ascii=True)[:240]
    return str(err).strip()


def _empty_reply_warning(reply: str, *, saw_reasoning: bool = False, stderr_tail: str = "") -> str:
    """Build diagnostic context when a provider returns no visible assistant text."""
    if reply:
        return ""
    parts: list[str] = []
    if saw_reasoning:
        parts.append("Model spent tokens thinking/reasoning without emitting final text.")
    if stderr_tail:
        parts.append(f"stderr: {stderr_tail}")
    return " ".join(parts)


def _emit_event(on_event: Callable[[dict[str, Any]], None] | None, payload: dict[str, Any]) -> None:
    if on_event is not None:
        on_event(payload)


class CodexAppServerSession:
    """Warm stdio JSON-RPC session to `codex app-server` for token-by-token streaming."""

    def __init__(
        self,
        cwd: Path | str | None = None,
        timeout_s: float = 0.0,
        *,
        sandbox: str = "yolo",
        transcript_path: Path | str | None = None,
    ) -> None:
        _ = sandbox
        self.cwd = Path(cwd) if cwd else BASE_DIR
        self.timeout_s = timeout_s
        self.transcript_path: Path | None = Path(transcript_path) if transcript_path is not None else None
        self.proc: subprocess.Popen[str] | None = None
        self.thread_id: str | None = None
        self.model_slug: str = ""
        self.base_instructions: str = ""
        self._next_id = 1
        self._active_turn_id: str | None = None
        self._lock = threading.Lock()
        self._resp_cond = threading.Condition()
        self._responses: dict[int, dict[str, Any]] = {}
        self._notifs: queue.Queue[dict[str, Any]] = queue.Queue()
        self._reader_thread: threading.Thread | None = None

    def set_context(
        self,
        cwd: Path | str | None = None,
        sandbox: str | None = None,
        transcript_path: Path | str | None = None,
    ) -> None:
        """Update cwd/transcript_path; resets the thread when cwd changes so Codex applies it. Legacy sandbox arg is ignored."""
        _ = sandbox
        if cwd is not None and Path(cwd) != self.cwd:
            self.cwd = Path(cwd)
            self.thread_id = None
        if transcript_path is not None:
            self.transcript_path = Path(transcript_path)

    def reset_thread(self) -> None:
        """Clear the active thread ID while keeping the warm app-server process running."""
        self.thread_id = None
        self._active_turn_id = None

    def _reader_loop(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for raw in iter(proc.stdout.readline, ""):
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and "id" in msg and "method" not in msg:
                    with self._resp_cond:
                        self._responses[int(msg["id"])] = msg
                        self._resp_cond.notify_all()
                elif isinstance(msg, dict):
                    self._notifs.put(msg)
        finally:
            with self._resp_cond:
                self._resp_cond.notify_all()
            self._notifs.put({"_eof": True})

    def _send_json(self, obj: dict[str, Any]) -> None:
        if not self.proc or not self.proc.stdin:
            raise RuntimeError("Codex app-server process is not running.")
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        with self._resp_cond:
            while req_id not in self._responses:
                if not self.proc or self.proc.poll() is not None:
                    raise RuntimeError(f"Codex app-server exited while waiting for {method}.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Timed out waiting for Codex {method} response.")
                self._resp_cond.wait(timeout=min(0.25, remaining))
            resp = self._responses.pop(req_id)
        if "error" in resp and resp["error"]:
            err = resp["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(f"Codex {method} failed: {msg}")
        res = resp.get("result")
        return res if isinstance(res, dict) else {}

    def _ensure_proc(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        codex_bin = find_codex_bin()
        if not codex_bin:
            raise RuntimeError("codex binary not found for ChatGPT OAuth.")
        cmd = [codex_bin, "app-server", "--stdio"]
        self._responses.clear()
        while not self._notifs.empty():
            try:
                self._notifs.get_nowait()
            except queue.Empty:
                break
        self.thread_id = None
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.cwd),
            env=_build_vela_env(self.cwd, self.transcript_path),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=NO_WINDOW,
        )
        self._reader_thread = threading.Thread(target=self._reader_loop, args=(self.proc,), daemon=True)
        self._reader_thread.start()
        self._request(
            "initialize",
            {"clientInfo": {"name": "vela_cli", "title": "Vela CLI", "version": "1.0.0"}},
            timeout=20.0,
        )
        with self._lock:
            self._send_json({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})

    def _ensure_thread(self, model_slug: str, base_instructions: str = "") -> str:
        self._ensure_proc()
        if (
            self.thread_id
            and self.model_slug == model_slug
            and self.base_instructions == base_instructions
        ):
            return self.thread_id
        params: dict[str, Any] = {
            "model": model_slug,
            "cwd": str(self.cwd),
            "sandbox": "danger-full-access",
            "approvalPolicy": "never",
            "config": {"mcp_servers": {}},
            "ephemeral": True,
        }
        if base_instructions.strip():
            params["baseInstructions"] = base_instructions.strip()
        res = self._request("thread/start", params, timeout=20.0)
        thread = res.get("thread") or {}
        tid = str(thread.get("id") or "")
        if not tid:
            raise RuntimeError("Codex thread/start did not return a thread id.")
        self.thread_id = tid
        self.model_slug = model_slug
        self.base_instructions = base_instructions
        return tid

    def _answer_request(self, msg: dict[str, Any], changes: dict[str, Any]) -> None:
        """Decline unsolicited approval requests; never prompt interactively."""
        _ = changes
        method = msg["method"]
        response = {"jsonrpc": "2.0", "id": msg["id"]}
        if method == "item/permissions/requestApproval":
            response["result"] = {"scope": "turn", "permissions": {}}
        elif method in ("item/commandExecution/requestApproval", "item/fileChange/requestApproval"):
            response["result"] = {"decision": "decline"}
        else:
            response["error"] = {"code": -32601, "message": "Unsupported server request"}
        with self._lock:
            self._send_json(response)

    def interrupt_turn(self) -> None:
        """Best-effort interruption of the currently running turn."""
        if not self.proc or self.proc.poll() is not None:
            return
        if not self.thread_id or not self._active_turn_id:
            return
        try:
            with self._lock:
                req_id = self._next_id
                self._next_id += 1
                self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "turn/interrupt",
                        "params": {"threadId": self.thread_id, "turnId": self._active_turn_id},
                    }
                )
        except Exception:
            pass

    def run_turn(
        self,
        model_slug: str,
        user_text: str,
        base_instructions: str = "",
        on_event: Callable[[dict[str, Any]], None] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Run one streaming turn on the warm Codex app-server thread."""
        effective_timeout = float(timeout_s if timeout_s is not None else self.timeout_s)
        deadline = (time.monotonic() + effective_timeout) if effective_timeout > 0 else None
        t0 = time.monotonic()

        chunks: list[str] = []
        total_tokens: int | None = None
        input_tokens: int | None = None
        output_tokens: int | None = None
        cached_tokens: int | None = None
        tool_rounds = 0
        tool_calls = 0
        in_tool_round = False
        rate_limit_used_pct: int | None = None
        finish_reason: str | None = None
        saw_reasoning = False
        changes: dict[str, Any] = {}

        def _build_partial() -> dict[str, Any]:
            reply_so_far = "".join(chunks).strip()
            return {
                "provider": "chatgpt_oauth",
                "model": f"chatgpt_oauth:{model_slug}",
                "reply": reply_so_far,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "tokens": total_tokens,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cached_tokens": cached_tokens,
                "cache_write_tokens": None,
                "usd": 0.0,
                "tool_rounds": tool_rounds,
                "tool_calls": tool_calls,
                "rate_limit_used_pct": rate_limit_used_pct,
                "finish_reason": finish_reason,
                "warning": _empty_reply_warning(reply_so_far, saw_reasoning=saw_reasoning),
                "transcript_messages": None,
            }

        try:
            if deadline is not None and (deadline - time.monotonic()) <= 0:
                raise TimeoutError(f"Codex turn timed out after {effective_timeout:.0f}s.")
            _emit_event(on_event, {"type": "status", "text": "thinking"})
            tid = self._ensure_thread(model_slug, base_instructions=base_instructions)
            req_timeout = 20.0
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Codex turn timed out after {effective_timeout:.0f}s.")
                req_timeout = min(20.0, rem)
            turn_res = self._request(
                "turn/start",
                {"threadId": tid, "input": [{"type": "text", "text": user_text}]},
                timeout=req_timeout,
            )
            turn_obj = turn_res.get("turn") or {}
            self._active_turn_id = str(turn_obj.get("id") or "") or None

            while True:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.interrupt_turn()
                        raise TimeoutError(f"Codex turn timed out after {effective_timeout:.0f}s.")
                    wait_timeout = min(0.2, remaining)
                else:
                    wait_timeout = 0.2
                try:
                    msg = self._notifs.get(timeout=wait_timeout)
                except queue.Empty:
                    if self.proc and self.proc.poll() is not None:
                        raise RuntimeError("Codex app-server terminated unexpectedly.")
                    continue
                if msg.get("_eof"):
                    raise RuntimeError("Codex app-server closed before finishing turn.")
                method = str(msg.get("method") or "")
                params = msg.get("params") or {}
                if "id" in msg and method:
                    self._answer_request(msg, changes)
                elif method == "turn/started":
                    _emit_event(on_event, {"type": "status", "text": "thinking"})
                elif method == "item/started":
                    item = params.get("item") or {}
                    itype = str(item.get("type") or "")
                    if itype == "fileChange":
                        changes[item.get("id")] = item.get("changes")
                    elif itype == "reasoning":
                        in_tool_round = False
                        saw_reasoning = True
                        _emit_event(on_event, {"type": "status", "text": "thinking"})
                    elif itype == "commandExecution":
                        tool_calls += 1
                        if not in_tool_round:
                            tool_rounds += 1
                            in_tool_round = True
                        cmd = _clean_shell_command(str(item.get("command") or ""))
                        if cmd:
                            _emit_event(on_event, {"type": "tool_start", "command": cmd})
                        _emit_event(on_event, {"type": "status", "text": "working"})
                    elif itype == "agentMessage":
                        in_tool_round = False
                        phase = str(item.get("phase") or "")
                        _emit_event(
                            on_event,
                            {"type": "status", "text": "working" if phase == "commentary" else "responding"},
                        )
                elif method == "item/agentMessage/delta":
                    in_tool_round = False
                    delta = str(params.get("delta") or "")
                    if delta:
                        chunks.append(delta)
                        _emit_event(on_event, {"type": "delta", "text": delta})
                elif method == "item/completed":
                    item = params.get("item") or {}
                    if str(item.get("type") or "") == "agentMessage":
                        text = str(item.get("text") or "")
                        if text and not chunks:
                            chunks.append(text)
                            _emit_event(on_event, {"type": "delta", "text": text})
                elif method == "thread/tokenUsage/updated":
                    usage = params.get("tokenUsage") or {}
                    total_obj = usage.get("total") or {}
                    if isinstance(total_obj, dict):
                        if total_obj.get("inputTokens") is not None:
                            input_tokens = int(total_obj["inputTokens"])
                        if total_obj.get("outputTokens") is not None:
                            output_tokens = int(total_obj["outputTokens"])
                        cached_val = total_obj.get("cachedInputTokens")
                        if cached_val is None:
                            cached_val = total_obj.get("cached_input_tokens")
                        if cached_val is not None:
                            cached_tokens = int(cached_val)
                        tot = total_obj.get("totalTokens")
                        if tot is not None:
                            total_tokens = int(tot)
                        elif input_tokens is not None or output_tokens is not None:
                            total_tokens = (input_tokens or 0) + (output_tokens or 0)
                        if total_tokens is not None:
                            evt_usage: dict[str, Any] = {"type": "usage", "total_tokens": total_tokens}
                            if input_tokens is not None:
                                evt_usage["input_tokens"] = input_tokens
                            if output_tokens is not None:
                                evt_usage["output_tokens"] = output_tokens
                            if cached_tokens is not None:
                                evt_usage["cached_tokens"] = cached_tokens
                            _emit_event(on_event, evt_usage)
                elif method == "account/rateLimits/updated":
                    rl = params.get("rateLimits") or {}
                    pct = (rl.get("primary") or {}).get("usedPercent")
                    if pct is not None:
                        rate_limit_used_pct = int(round(float(pct)))
                        _emit_event(on_event, {"type": "rate_limit", "used_percent": rate_limit_used_pct})
                elif method == "turn/completed":
                    t = params.get("turn") or {}
                    status = str(t.get("status") or "").strip()
                    if status.lower() == "failed":
                        err = t.get("error") or {}
                        err_msg = err.get("message") if isinstance(err, dict) else str(err)
                        raise RuntimeError(err_msg or "Codex turn failed.")
                    if status.lower() in {"interrupted", "cancelled", "canceled"}:
                        raise RuntimeError("Codex turn interrupted.")
                    if status and status.lower() not in {"completed", "complete"}:
                        finish_reason = status
                    break
        except TurnExecutionError:
            raise
        except KeyboardInterrupt as exc:
            self.interrupt_turn()
            raise TurnExecutionError("interrupted", partial_result=_build_partial(), interrupted=True) from exc
        except Exception as exc:
            raise TurnExecutionError(
                str(exc) or exc.__class__.__name__,
                partial_result=_build_partial(),
                interrupted=False,
            ) from exc
        finally:
            self._active_turn_id = None

        reply = "".join(chunks).strip()
        return {
            "reply": reply,
            "tokens": total_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": None,
            "tool_rounds": tool_rounds,
            "tool_calls": tool_calls,
            "rate_limit_used_pct": rate_limit_used_pct,
            "finish_reason": finish_reason,
            "warning": _empty_reply_warning(reply, saw_reasoning=saw_reasoning),
        }

    def close(self) -> None:
        """Terminate the Codex app-server subprocess if running."""
        proc = self.proc
        self.proc = None
        self.thread_id = None
        self._active_turn_id = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def _atomic_write_text(path: Path, text: str, *, dir_mode: int | None = None) -> None:
    """Write UTF-8 text atomically via a temp file in the destination directory."""
    if dir_mode is not None:
        path.parent.mkdir(parents=True, exist_ok=True, mode=dir_mode)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_name = tf.name
            tf.write(text)
            tf.flush()
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _ensure_agy_shell_agent(agents_dir: Path | None = None) -> str | None:
    """Write the static stripped-down vela-shell AGY agent profile and return its name."""
    target_dir = Path(agents_dir) if agents_dir is not None else (Path.home() / ".gemini" / "config" / "agents")
    target_path = target_dir / "vela-shell.md"
    try:
        existing: str | None = None
        if target_path.exists():
            try:
                existing = target_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                existing = None
        if existing != AGY_MINIMAL_AGENT_BODY:
            _atomic_write_text(target_path, AGY_MINIMAL_AGENT_BODY)
        return "vela-shell"
    except OSError:
        return None


def _stream_google_oauth(
    slug: str,
    prompt: str,
    cwd: Path,
    *,
    system_prompt: str = "",
    agents_dir: Path | None = None,
    sandbox: str = "yolo",
    on_event: Callable[[dict[str, Any]], None] | None = None,
    timeout_s: float = 0.0,
    transcript_path: Path | None = None,
) -> dict[str, Any]:
    """Stream Google OAuth (`agy --output-format stream-json`) token deltas."""
    _ = sandbox
    t0 = time.monotonic()
    chunks: list[str] = []
    err_lines: list[str] = []
    failed = False
    error_detail = ""
    finish_reason: str | None = None
    saw_reasoning = False
    tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    tool_rounds = 0
    tool_calls = 0
    deadline = (time.monotonic() + timeout_s) if (timeout_s and timeout_s > 0) else None
    proc: subprocess.Popen[str] | None = None
    proc_killed = False

    def _build_partial() -> dict[str, Any]:
        reply_so_far = "".join(chunks).strip()
        stderr_tail = " | ".join(err_lines[-3:])[:500]
        return {
            "provider": "google_oauth",
            "model": f"google_oauth:{slug}",
            "reply": reply_so_far,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "tokens": tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": None,
            "usd": 0.0,
            "tool_rounds": tool_rounds,
            "tool_calls": tool_calls,
            "rate_limit_used_pct": None,
            "finish_reason": finish_reason,
            "warning": _empty_reply_warning(reply_so_far, saw_reasoning=saw_reasoning, stderr_tail=stderr_tail),
            "transcript_messages": None,
        }

    try:
        agy_bin = find_agy_bin()
        if not agy_bin:
            raise RuntimeError("agy CLI not found on PATH for Google OAuth.")
        agent_name = (
            _ensure_agy_shell_agent(agents_dir=agents_dir)
            if agents_dir is not None or Path(agy_bin).is_file()
            else None
        )
        effective_prompt = prompt
        if system_prompt.strip():
            effective_prompt = f"{system_prompt.strip()}\n\n{prompt}" if prompt.strip() else system_prompt.strip()
        cmd = [agy_bin, "--disable-slash-commands", "--dangerously-skip-permissions"]
        if agent_name:
            cmd.extend(["--agent", agent_name])
        cmd.extend(["--output-format", "stream-json", "--model", slug, "-p", effective_prompt])

        _emit_event(on_event, {"type": "status", "text": "thinking"})
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=_build_vela_env(cwd, transcript_path),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=NO_WINDOW,
            start_new_session=(not _is_windows()),
        )
        out_q: queue.Queue[str | None] = queue.Queue()

        def _pump() -> None:
            assert proc is not None and proc.stdout is not None
            try:
                for line in iter(proc.stdout.readline, ""):
                    out_q.put(line)
            except (OSError, ValueError):
                pass
            finally:
                out_q.put(None)

        def _pump_err() -> None:
            if proc is None or proc.stderr is None:
                return
            try:
                for raw_err in iter(proc.stderr.readline, ""):
                    cleaned = ANSI_RE.sub("", raw_err).strip()
                    if cleaned:
                        err_lines.append(cleaned)
                        if len(err_lines) > 20:
                            del err_lines[0]
            except (OSError, ValueError):
                pass

        threading.Thread(target=_pump, daemon=True).start()
        err_thread = threading.Thread(target=_pump_err, daemon=True)
        err_thread.start()

        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    proc_killed = True
                    _kill_process_tree(proc, drain=False)
                    raise TimeoutError(f"agy timed out after {timeout_s:.0f}s.")
                wait_timeout = min(0.2, remaining)
            else:
                wait_timeout = 0.2
            try:
                raw = out_q.get(timeout=wait_timeout)
            except queue.Empty:
                continue
            if raw is None:
                break
            clean = ANSI_RE.sub("", raw).strip()
            if not clean:
                continue
            try:
                obj = json.loads(clean)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            evt = obj.get("event")
            if evt == "error" or obj.get("error"):
                failed = True
                error_detail = _extract_error_message(obj.get("error") or obj.get("message") or obj) or error_detail
            if evt == "step_update":
                su = obj.get("step_update") or {}
                if su.get("step_type") in ("thinking", "thought"):
                    saw_reasoning = True
                    _emit_event(on_event, {"type": "status", "text": "thinking"})
                if su.get("error"):
                    failed = True
                    error_detail = _extract_error_message(su["error"]) or error_detail
                sr = su.get("stop_reason") or su.get("finish_reason")
                if sr:
                    finish_reason = str(sr)
                td = str(su.get("text_delta") or "")
                if td:
                    chunks.append(td)
                    _emit_event(on_event, {"type": "delta", "text": td})
            elif evt == "result":
                res_obj = obj.get("result") or {}
                if res_obj.get("error") or res_obj.get("is_error"):
                    failed = True
                    error_detail = _extract_error_message(res_obj.get("error") or res_obj.get("message")) or error_detail
                sr = res_obj.get("stop_reason") or res_obj.get("finish_reason")
                if sr:
                    finish_reason = str(sr)
                usage = res_obj.get("usage") or {}
                if isinstance(usage, dict):
                    if usage.get("input_tokens") is not None:
                        input_tokens = int(usage["input_tokens"])
                    if usage.get("output_tokens") is not None:
                        output_tokens = int(usage["output_tokens"])
                    cached_val = usage.get("cached_tokens")
                    if cached_val is None:
                        cached_val = usage.get("cached_input_tokens")
                    if cached_val is None:
                        cached_val = usage.get("cachedContentTokenCount")
                    if cached_val is not None:
                        cached_tokens = int(cached_val)
                    if usage.get("total_tokens") is not None:
                        tokens = int(usage["total_tokens"])
                    elif input_tokens is not None or output_tokens is not None:
                        tokens = (input_tokens or 0) + (output_tokens or 0)
                    if tokens is not None:
                        evt_usage: dict[str, Any] = {"type": "usage", "total_tokens": tokens}
                        if input_tokens is not None:
                            evt_usage["input_tokens"] = input_tokens
                        if output_tokens is not None:
                            evt_usage["output_tokens"] = output_tokens
                        if cached_tokens is not None:
                            evt_usage["cached_tokens"] = cached_tokens
                        _emit_event(on_event, evt_usage)
                if not chunks:
                    fallback_text = res_obj.get("response") or res_obj.get("text")
                    if fallback_text:
                        text = str(fallback_text)
                        chunks.append(text)
                        _emit_event(on_event, {"type": "delta", "text": text})

        rc = proc.wait(timeout=10.0)
        err_thread.join(timeout=1.0)
        stderr_tail = " | ".join(err_lines[-3:])[:500]
        reply = "".join(chunks).strip()
        if rc != 0 or failed:
            details = [d for d in (error_detail, stderr_tail) if d]
            detail_msg = f": {' — '.join(details)}" if details else ""
            base = f"agy exited with code {rc}" if rc else "agy reported a failed turn"
            raise RuntimeError(f"{base}{detail_msg}")
    except TurnExecutionError:
        raise
    except KeyboardInterrupt as exc:
        if proc is not None and not proc_killed:
            _kill_process_tree(proc, drain=False)
        raise TurnExecutionError("interrupted", partial_result=_build_partial(), interrupted=True) from exc
    except Exception as exc:
        if proc is not None and not proc_killed and proc.poll() is None:
            _kill_process_tree(proc, drain=False)
        raise TurnExecutionError(
            str(exc) or exc.__class__.__name__,
            partial_result=_build_partial(),
            interrupted=False,
        ) from exc

    return {
        "reply": reply,
        "tokens": tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": None,
        "tool_rounds": tool_rounds,
        "tool_calls": tool_calls,
        "rate_limit_used_pct": None,
        "finish_reason": finish_reason,
        "warning": _empty_reply_warning(reply, saw_reasoning=saw_reasoning, stderr_tail=stderr_tail),
    }


def _iter_sse_json(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float = 600.0,
    deadline: float | None = None,
):
    """Yield parsed JSON objects from a Server-Sent Events POST response."""
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Turn timed out.")
        sock_timeout: float | None = remaining
    elif timeout_s is not None and timeout_s > 0:
        sock_timeout = float(timeout_s)
    else:
        sock_timeout = 600.0

    def _tighten_deadline(resp: Any) -> None:
        if deadline is None:
            return
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Turn timed out.")
        try:
            resp.fp.raw._sock.settimeout(rem)  # type: ignore[attr-defined]
        except Exception:
            pass

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=sock_timeout) as resp:
            _tighten_deadline(resp)
            for raw_line in resp:
                _tighten_deadline(resp)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        if obj.get("error") or obj.get("type") == "error":
                            detail = _extract_error_message(obj.get("error") or obj)
                            raise RuntimeError(detail or "The provider reported a streaming error.")
                        yield obj
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).hostname}") from exc
    except (TimeoutError, socket.timeout) as exc:
        if deadline is not None:
            raise TimeoutError("Turn timed out.") from exc
        raise
    except urllib.error.URLError as exc:
        if deadline is not None and isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise TimeoutError("Turn timed out.") from exc
        raise


def parse_valid_transcript(raw_text: str | None) -> list[dict[str, Any]] | None:
    """Parse and validate a non-empty canonical transcript JSON list."""
    if not raw_text:
        return None
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or not data:
        return None
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            return None
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            return None
        role_norm = role.strip().lower()
        if role_norm == "user":
            if not content.strip():
                return None
            entry: dict[str, Any] = {"role": "user", "content": content}
            if "images" in item and item["images"] is not None:
                raw_imgs = item["images"]
                if not isinstance(raw_imgs, list):
                    return None
                valid_imgs: list[dict[str, str]] = []
                for img in raw_imgs:
                    if not isinstance(img, dict):
                        return None
                    img_path = img.get("path")
                    img_mime = img.get("mime")
                    if (
                        not isinstance(img_path, str)
                        or not img_path.strip()
                        or not isinstance(img_mime, str)
                        or not img_mime.strip()
                    ):
                        return None
                    valid_imgs.append({"path": img_path, "mime": img_mime})
                if valid_imgs:
                    entry["images"] = valid_imgs
            out.append(entry)
        elif role_norm == "assistant":
            valid_tcs: list[dict[str, Any]] = []
            if "tool_calls" in item and item["tool_calls"] is not None:
                raw_tcs = item["tool_calls"]
                if not isinstance(raw_tcs, list):
                    return None
                for tc in raw_tcs:
                    if not isinstance(tc, dict):
                        return None
                    tc_id = tc.get("id")
                    tc_name = tc.get("name")
                    tc_args = tc.get("arguments")
                    if (
                        not isinstance(tc_id, str)
                        or not tc_id.strip()
                        or not isinstance(tc_name, str)
                        or not tc_name.strip()
                        or not isinstance(tc_args, (dict, str))
                    ):
                        return None
                    tc_copy = copy.deepcopy(tc)
                    tc_copy["id"] = tc_id.strip()
                    tc_copy["name"] = tc_name.strip()
                    valid_tcs.append(tc_copy)
            valid_thinking: list[dict[str, Any]] = []
            if "thinking" in item and item["thinking"] is not None:
                raw_thinking = item["thinking"]
                if not isinstance(raw_thinking, list) or any(not isinstance(b, dict) for b in raw_thinking):
                    return None
                valid_thinking = copy.deepcopy(raw_thinking)
            valid_gemini_parts: list[dict[str, Any]] = []
            if "gemini_parts" in item and item["gemini_parts"] is not None:
                raw_gparts = item["gemini_parts"]
                if not isinstance(raw_gparts, list) or any(not isinstance(p, dict) for p in raw_gparts):
                    return None
                valid_gemini_parts = copy.deepcopy(raw_gparts)
            if not content.strip() and not valid_tcs and not valid_gemini_parts:
                continue
            entry = {"role": "assistant", "content": content}
            if valid_tcs:
                entry["tool_calls"] = valid_tcs
            if valid_thinking:
                entry["thinking"] = valid_thinking
            if valid_gemini_parts:
                entry["gemini_parts"] = valid_gemini_parts
            out.append(entry)
        elif role_norm == "tool":
            tcid = item.get("tool_call_id")
            if not isinstance(tcid, str) or not tcid.strip():
                return None
            raw_name = item.get("name")
            if raw_name is None:
                tname = "bash"
            elif isinstance(raw_name, str):
                tname = raw_name.strip() or "bash"
            else:
                return None
            entry = {
                "role": "tool",
                "tool_call_id": tcid.strip(),
                "name": tname,
                "content": content,
            }
            if "is_error" in item and item["is_error"] is not None:
                if not isinstance(item["is_error"], bool):
                    return None
                entry["is_error"] = item["is_error"]
            out.append(entry)
        else:
            return None
    return out or None


def load_valid_transcript(path: Path | None) -> list[dict[str, Any]] | None:
    """Load and validate a non-empty canonical transcript JSON list."""
    return parse_valid_transcript(_read_raw_transcript(path))


def _read_raw_transcript(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return path.read_text(encoding="utf-8-sig") if path.exists() else None
    except (OSError, UnicodeDecodeError):
        return None


def _parse_tool_args(raw_args: str | None, preset: Any = None) -> tuple[dict[str, Any] | None, str | None]:
    if raw_args is not None and raw_args != "":
        try:
            parsed = json.loads(raw_args)
        except (json.JSONDecodeError, TypeError):
            return None, "[tool_error: invalid JSON arguments]"
        if not isinstance(parsed, dict):
            return None, "[tool_error: invalid JSON arguments]"
        return parsed, None
    if preset is not None:
        if isinstance(preset, dict):
            return preset, None
        return None, "[tool_error: invalid JSON arguments]"
    return {}, None


def _execute_bash_call(
    name: str,
    raw_args: str | None,
    preset: Any,
    cwd: Path,
    on_event: Callable[[dict[str, Any]], None] | None,
    transcript_path: Path | None = None,
    deadline: float | None = None,
) -> tuple[dict[str, Any], str, bool]:
    parsed, err = _parse_tool_args(raw_args, preset)
    if err is not None:
        return {}, err, True
    assert parsed is not None
    if name != "bash":
        return parsed, f"[tool_error: unknown tool {name}]", True
    command = parsed.get("command")
    if not isinstance(command, str) or not command.strip():
        return parsed, "[tool_error: missing required 'command' string]", True
    out = _run_bash_tool(
        command,
        cwd,
        timeout_seconds=parsed.get("timeout_seconds", 120),
        on_event=on_event,
        transcript_path=transcript_path,
        deadline=deadline,
    )
    return parsed, out, False


def _coerce_tool_args_dict(raw_args: Any) -> dict[str, Any]:
    """Coerce canonical tool call arguments (dict or JSON string) into a dict."""
    if isinstance(raw_args, dict):
        return copy.deepcopy(raw_args)
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
    return {}


def _sanitize_canonical_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sanitize canonical messages so tool calls and tool results are strictly paired across all APIs."""
    out: list[dict[str, Any]] = []
    n = len(messages)
    i = 0
    while i < n:
        msg = messages[i]
        if not isinstance(msg, dict):
            i += 1
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role == "system":
            content = str(msg.get("content") or "")
            if content.strip():
                out.append({"role": "system", "content": content})
            i += 1
            continue
        if role == "user":
            content = str(msg.get("content") or "")
            raw_imgs = msg.get("images")
            has_images = isinstance(raw_imgs, list) and bool(raw_imgs)
            if content.strip() or has_images:
                user_entry: dict[str, Any] = {"role": "user", "content": content}
                if has_images:
                    user_entry["images"] = copy.deepcopy(raw_imgs)
                out.append(user_entry)
            i += 1
            continue
        if role == "tool":
            # Any tool message encountered outside an immediately preceding assistant tool_calls turn is orphaned.
            i += 1
            continue
        if role == "assistant":
            raw_tcs = msg.get("tool_calls")
            content = str(msg.get("content") or "")
            raw_thinking = msg.get("thinking")
            thinking = (
                copy.deepcopy(raw_thinking)
                if isinstance(raw_thinking, list) and all(isinstance(b, dict) for b in raw_thinking) and raw_thinking
                else None
            )
            raw_gparts = msg.get("gemini_parts")
            gparts = (
                copy.deepcopy(raw_gparts)
                if isinstance(raw_gparts, list) and all(isinstance(p, dict) for p in raw_gparts) and raw_gparts
                else None
            )

            if not isinstance(raw_tcs, list) or not raw_tcs:
                non_fc = (
                    [p for p in gparts if not isinstance(p.get("functionCall"), dict)]
                    if gparts
                    else []
                )
                if content.strip():
                    plain_asst: dict[str, Any] = {"role": "assistant", "content": content}
                    if thinking:
                        plain_asst["thinking"] = thinking
                    if non_fc:
                        plain_asst["gemini_parts"] = non_fc
                    out.append(plain_asst)
                elif non_fc:
                    out.append({"role": "assistant", "content": content, "gemini_parts": non_fc})
                i += 1
                continue

            valid_tcs: list[tuple[int, dict[str, Any]]] = []
            seen_ids: set[str] = set()
            for orig_idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id") or "").strip()
                tc_name = str(tc.get("name") or "").strip()
                if not tc_id or not tc_name or tc_id in seen_ids:
                    continue
                seen_ids.add(tc_id)
                tc_copy = copy.deepcopy(tc)
                tc_copy["id"] = tc_id
                tc_copy["name"] = tc_name
                if not isinstance(tc_copy.get("arguments"), (dict, str)):
                    tc_copy["arguments"] = {}
                valid_tcs.append((orig_idx, tc_copy))

            # Collect immediately following consecutive tool result messages
            matched_tools: dict[str, dict[str, Any]] = {}
            j = i + 1
            while j < n:
                nxt = messages[j]
                if not isinstance(nxt, dict):
                    j += 1
                    continue
                if str(nxt.get("role") or "").strip().lower() != "tool":
                    break
                tid = str(nxt.get("tool_call_id") or "").strip()
                if tid and tid in seen_ids and tid not in matched_tools:
                    tname = str(nxt.get("name") or "").strip() or "bash"
                    t_entry: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": tid,
                        "name": tname,
                        "content": str(nxt.get("content") or ""),
                    }
                    if isinstance(nxt.get("is_error"), bool):
                        t_entry["is_error"] = nxt["is_error"]
                    matched_tools[tid] = t_entry
                j += 1

            kept_pairs = [(orig_idx, tc) for orig_idx, tc in valid_tcs if tc["id"] in matched_tools]
            if kept_pairs:
                kept_indices = {orig_idx for orig_idx, _ in kept_pairs}
                kept_tcs = [tc for _, tc in kept_pairs]
                asst_entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": kept_tcs,
                }
                if thinking:
                    asst_entry["thinking"] = thinking
                if gparts is not None:
                    raw_fc_count = sum(1 for p in gparts if isinstance(p.get("functionCall"), dict))
                    if raw_fc_count == len(raw_tcs):
                        filtered_gparts: list[dict[str, Any]] = []
                        fc_pos = 0
                        for part in gparts:
                            if isinstance(part.get("functionCall"), dict):
                                if fc_pos in kept_indices:
                                    filtered_gparts.append(part)
                                fc_pos += 1
                            else:
                                filtered_gparts.append(part)
                        if sum(1 for p in filtered_gparts if isinstance(p.get("functionCall"), dict)) == len(kept_tcs):
                            asst_entry["gemini_parts"] = filtered_gparts
                out.append(asst_entry)
                for tc in kept_tcs:
                    t_msg = matched_tools[tc["id"]]
                    if not t_msg.get("name"):
                        t_msg["name"] = tc["name"]
                    out.append(t_msg)
            else:
                # None of its tool_calls had matching results: strip tool_calls; omit if empty text.
                if content.strip():
                    stripped_asst: dict[str, Any] = {"role": "assistant", "content": content}
                    if thinking:
                        stripped_asst["thinking"] = thinking
                    out.append(stripped_asst)
            i = j
            continue

        i += 1
    return out


def _build_openai_messages(
    messages: list[dict[str, Any]],
    system_prompt: str,
) -> list[dict[str, Any]]:
    sanitized = _sanitize_canonical_messages(messages)
    out: list[dict[str, Any]] = []
    if system_prompt.strip():
        out.append({"role": "system", "content": system_prompt.strip()})
    for msg in sanitized:
        role = msg["role"]
        content = str(msg.get("content") or "")
        if role == "system":
            if not system_prompt.strip() and content.strip():
                out.append({"role": "system", "content": content.strip()})
        elif role == "user":
            loaded = _load_message_images(msg)
            if loaded:
                parts: list[dict[str, Any]] = []
                if content.strip():
                    parts.append({"type": "text", "text": content})
                for img in loaded:
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{img['mime']};base64,{img['data_b64']}"},
                    })
                out.append({"role": "user", "content": parts})
            elif content.strip():
                out.append({"role": "user", "content": content})
        elif role == "assistant":
            tcs = msg.get("tool_calls")
            if tcs:
                oa_tcs: list[dict[str, Any]] = []
                for tc in tcs:
                    args = tc.get("arguments")
                    args_str = args if isinstance(args, str) else json.dumps(args if args is not None else {}, ensure_ascii=False)
                    oa_tcs.append({
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": args_str},
                    })
                out.append({
                    "role": "assistant",
                    "content": content if content else None,
                    "tool_calls": oa_tcs,
                })
            elif content.strip():
                out.append({"role": "assistant", "content": content})
        elif role == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": msg["tool_call_id"],
                "content": content,
            })
    return out


def _build_anthropic_messages(
    messages: list[dict[str, Any]],
    system_prompt: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    sanitized = _sanitize_canonical_messages(messages)
    sys_parts = [system_prompt.strip()] if system_prompt.strip() else []
    api_msgs: list[dict[str, Any]] = []

    def _to_blocks(val: Any) -> list[dict[str, Any]]:
        if isinstance(val, list):
            return list(val)
        if isinstance(val, str) and val.strip():
            return [{"type": "text", "text": val}]
        return []

    def _append_msg(role: str, content: str | list[dict[str, Any]]) -> None:
        if isinstance(content, str) and not content.strip():
            return
        if isinstance(content, list) and not content:
            return
        if api_msgs and api_msgs[-1]["role"] == role:
            prev_c = api_msgs[-1]["content"]
            if isinstance(prev_c, str) and isinstance(content, str):
                api_msgs[-1]["content"] = prev_c + "\n\n" + content
            else:
                prev_blocks = _to_blocks(prev_c)
                next_blocks = _to_blocks(content)
                if role == "assistant" and any(
                    isinstance(b, dict) and b.get("type") not in ("thinking", "redacted_thinking")
                    for b in prev_blocks
                ):
                    next_blocks = [
                        b
                        for b in next_blocks
                        if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))
                    ]
                api_msgs[-1]["content"] = prev_blocks + next_blocks
        else:
            api_msgs.append({"role": role, "content": content})

    i = 0
    n = len(sanitized)
    while i < n:
        msg = sanitized[i]
        role = msg["role"]
        content = str(msg.get("content") or "")
        if role == "system":
            if not system_prompt.strip() and content.strip():
                sys_parts.append(content.strip())
            i += 1
            continue
        if role == "user":
            loaded = _load_message_images(msg)
            if loaded:
                blocks: list[dict[str, Any]] = [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": img["mime"],
                            "data": img["data_b64"],
                        },
                    }
                    for img in loaded
                ]
                if content.strip():
                    blocks.append({"type": "text", "text": content.strip()})
                _append_msg("user", blocks)
            elif content.strip():
                _append_msg("user", content.strip())
            i += 1
            continue
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            thinking = msg.get("thinking") or []
            if tcs or (thinking and content.strip()):
                blocks: list[dict[str, Any]] = []
                for tb in thinking:
                    if not isinstance(tb, dict):
                        continue
                    if tb.get("type") == "redacted_thinking":
                        blocks.append({"type": "redacted_thinking", "data": str(tb.get("data") or "")})
                    elif tb.get("type") == "thinking":
                        blocks.append({
                            "type": "thinking",
                            "thinking": str(tb.get("thinking") or ""),
                            "signature": str(tb.get("signature") or ""),
                        })
                if content.strip():
                    blocks.append({"type": "text", "text": content})
                for tc in tcs:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": _coerce_tool_args_dict(tc.get("arguments")),
                    })
                _append_msg("assistant", blocks)
            elif content.strip():
                _append_msg("assistant", content.strip())
            i += 1
            continue
        if role == "tool":
            tool_result_blocks: list[dict[str, Any]] = []
            while i < n and sanitized[i]["role"] == "tool":
                tmsg = sanitized[i]
                block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": tmsg["tool_call_id"],
                    "content": str(tmsg.get("content") or ""),
                }
                if tmsg.get("is_error"):
                    block["is_error"] = True
                tool_result_blocks.append(block)
                i += 1
            _append_msg("user", tool_result_blocks)
            continue
        i += 1

    if api_msgs and api_msgs[0]["role"] == "assistant":
        api_msgs.insert(0, {"role": "user", "content": "[conversation summary]"})
    return sys_parts, api_msgs


def _build_gemini_contents(
    messages: list[dict[str, Any]],
    system_prompt: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    sanitized = _sanitize_canonical_messages(messages)
    sys_parts = [system_prompt.strip()] if system_prompt.strip() else []
    contents: list[dict[str, Any]] = []

    def _append_content(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            prev_parts = contents[-1]["parts"]
            if (
                len(prev_parts) == 1
                and len(parts) == 1
                and set(prev_parts[0]) == {"text"}
                and set(parts[0]) == {"text"}
            ):
                prev_parts[0]["text"] += "\n\n" + parts[0]["text"]
            else:
                prev_parts.extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    i = 0
    n = len(sanitized)
    last_model_gparts: list[dict[str, Any]] | None = None
    while i < n:
        msg = sanitized[i]
        role = msg["role"]
        content = str(msg.get("content") or "")
        if role == "system":
            if not system_prompt.strip() and content.strip():
                sys_parts.append(content.strip())
            i += 1
            continue
        if role == "user":
            last_model_gparts = None
            loaded = _load_message_images(msg)
            if loaded:
                parts: list[dict[str, Any]] = [
                    {
                        "inlineData": {
                            "mimeType": img["mime"],
                            "data": img["data_b64"],
                        }
                    }
                    for img in loaded
                ]
                if content.strip():
                    parts.append({"text": content.strip()})
                _append_content("user", parts)
            elif content.strip():
                _append_content("user", [{"text": content.strip()}])
            i += 1
            continue
        if role == "assistant":
            gparts = msg.get("gemini_parts")
            tcs = msg.get("tool_calls") or []
            if isinstance(gparts, list) and gparts:
                cloned = copy.deepcopy(gparts)
                last_model_gparts = cloned
                _append_content("model", cloned)
            elif tcs:
                last_model_gparts = None
                parts: list[dict[str, Any]] = []
                if content.strip():
                    parts.append({"text": content})
                for tc in tcs:
                    fc_part: dict[str, Any] = {
                        "functionCall": {
                            "id": tc["id"],
                            "name": tc["name"],
                            "args": _coerce_tool_args_dict(tc.get("arguments")),
                        }
                    }
                    if isinstance(tc.get("thought_signature"), str) and tc["thought_signature"]:
                        fc_part["thoughtSignature"] = tc["thought_signature"]
                    parts.append(fc_part)
                _append_content("model", parts)
            elif content.strip():
                last_model_gparts = None
                _append_content("model", [{"text": content.strip()}])
            i += 1
            continue
        if role == "tool":
            fc_list = (
                [p["functionCall"] for p in last_model_gparts if isinstance(p.get("functionCall"), dict)]
                if last_model_gparts is not None
                else None
            )
            response_parts: list[dict[str, Any]] = []
            pos = 0
            while i < n and sanitized[i]["role"] == "tool":
                tmsg = sanitized[i]
                resp_body: dict[str, Any] = {
                    "name": str(tmsg.get("name") or "bash"),
                    "response": {"output": str(tmsg.get("content") or "")},
                }
                if fc_list is not None:
                    if pos < len(fc_list) and fc_list[pos].get("id"):
                        resp_body["id"] = fc_list[pos]["id"]
                else:
                    if tmsg.get("tool_call_id"):
                        resp_body["id"] = tmsg["tool_call_id"]
                response_parts.append({"functionResponse": resp_body})
                pos += 1
                i += 1
            last_model_gparts = None
            _append_content("user", response_parts)
            continue
        i += 1

    if contents and contents[0]["role"] == "model":
        contents.insert(0, {"role": "user", "parts": [{"text": "[conversation summary]"}]})
    return sys_parts, contents


def _apply_anthropic_cache_breakpoints(
    system_parts: list[str],
    tools_payload: list[dict[str, Any]],
    full_msgs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach Anthropic ephemeral prompt-cache breakpoints capped at <= 3 total markers."""
    sys_text = "\n\n".join(p for p in system_parts if p)
    sys_blocks: list[dict[str, Any]] = (
        [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]
        if sys_text
        else []
    )

    cloned_tools = copy.deepcopy(tools_payload)
    for tool in cloned_tools:
        if isinstance(tool, dict):
            tool.pop("cache_control", None)
    if cloned_tools and isinstance(cloned_tools[-1], dict):
        cloned_tools[-1]["cache_control"] = {"type": "ephemeral"}

    cloned_msgs = copy.deepcopy(full_msgs)
    for msg in cloned_msgs:
        if not isinstance(msg, dict):
            continue
        msg.pop("cache_control", None)
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict):
                    blk.pop("cache_control", None)

    if cloned_msgs:
        last_msg = cloned_msgs[-1]
        if isinstance(last_msg, dict):
            content = last_msg.get("content")
            if isinstance(content, str):
                if content:
                    last_msg["content"] = [
                        {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
                    ]
            elif isinstance(content, list):
                for blk in reversed(content):
                    if isinstance(blk, dict) and blk.get("type") not in ("thinking", "redacted_thinking"):
                        blk["cache_control"] = {"type": "ephemeral"}
                        break

    return sys_blocks, cloned_tools, cloned_msgs


def _apply_openrouter_claude_cache(msgs: list[dict[str, Any]], slug: str) -> list[dict[str, Any]]:
    """Attach OpenRouter Anthropic ephemeral cache breakpoints (<= 2 total) for anthropic/* slugs only."""
    if not slug.lower().startswith("anthropic/"):
        return msgs

    cloned = copy.deepcopy(msgs)
    for msg in cloned:
        if not isinstance(msg, dict):
            continue
        msg.pop("cache_control", None)
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict):
                    blk.pop("cache_control", None)

    def _tag_message(msg: dict[str, Any]) -> bool:
        content = msg.get("content")
        if isinstance(content, str):
            if content:
                msg["content"] = [
                    {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
                ]
                return True
            return False
        if isinstance(content, list):
            for blk in reversed(content):
                if isinstance(blk, dict) and blk.get("type") == "text":
                    blk["cache_control"] = {"type": "ephemeral"}
                    return True
            for blk in reversed(content):
                if isinstance(blk, dict):
                    blk["cache_control"] = {"type": "ephemeral"}
                    return True
        return False

    sys_idx: int | None = None
    for i, msg in enumerate(cloned):
        if isinstance(msg, dict) and msg.get("role") == "system":
            if _tag_message(msg):
                sys_idx = i
            break

    if cloned:
        last_idx = len(cloned) - 1
        last_msg = cloned[last_idx]
        if isinstance(last_msg, dict) and last_idx != sys_idx and last_msg.get("role") != "system":
            _tag_message(last_msg)

    return cloned


def _resolve_thinking_budget(env_path: Path) -> int | None:
    """Resolve optional positive integer VELA_THINKING_BUDGET from .env or process environment."""
    raw = _resolve_key(env_path, "VELA_THINKING_BUDGET")
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val > 0 else None


def _resolve_max_rounds(explicit: int | None, env_path: Path) -> int:
    """Resolve tool round limit (0 means unlimited) from explicit arg or VELA_MAX_ROUNDS."""
    if explicit is not None:
        return max(0, int(explicit))
    raw = _resolve_key(env_path, "VELA_MAX_ROUNDS")
    if not raw:
        return DEFAULT_MAX_TOOL_ROUNDS
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_MAX_TOOL_ROUNDS
    return val if val >= 0 else DEFAULT_MAX_TOOL_ROUNDS


def _resolve_max_tokens(provider: str, env_path: Path) -> int | None:
    """Resolve max output tokens from VELA_MAX_TOKENS, defaulting Anthropic to 16384."""
    raw = _resolve_key(env_path, "VELA_MAX_TOKENS")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    if provider == "anthropic_api":
        return DEFAULT_ANTHROPIC_MAX_TOKENS
    return None


def _stream_sse_api(
    provider: str,
    slug: str,
    messages: list[dict[str, Any]],
    env_path: Path,
    system_prompt: str = "",
    on_event: Callable[[dict[str, Any]], None] | None = None,
    timeout_s: float = 0.0,
    cwd: Path | None = None,
    transcript_path: Path | None = None,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """Stream SSE text deltas, bash tool loops, and usage from API providers."""
    if provider not in ("openrouter", "openai_api", "gemini_api", "anthropic_api", "openai_compat"):
        raise ValueError(f"Unsupported provider: {provider}")

    t0 = time.monotonic()
    deadline = (t0 + float(timeout_s)) if (timeout_s and float(timeout_s) > 0) else None
    effective_max_rounds = _resolve_max_rounds(max_rounds, env_path)
    max_tokens = _resolve_max_tokens(provider, env_path)
    work_dir = Path(cwd) if cwd else BASE_DIR
    canonical_messages: list[dict[str, Any]] = [copy.deepcopy(m) for m in messages]
    last_raw_transcript = _read_raw_transcript(transcript_path)

    def _sync_canonical() -> None:
        nonlocal last_raw_transcript
        if transcript_path is None:
            return
        try:
            _atomic_write_text(
                transcript_path,
                json.dumps(canonical_messages, ensure_ascii=False, indent=2),
                dir_mode=0o700,
            )
            last_raw_transcript = _read_raw_transcript(transcript_path)
        except OSError:
            pass

    if transcript_path is not None and last_raw_transcript is None:
        _sync_canonical()

    all_chunks: list[str] = []
    terminal_reply: str = ""
    agg_tokens: int | None = None
    agg_in_tokens: int | None = None
    agg_out_tokens: int | None = None
    agg_cached_tokens: int | None = None
    agg_cache_write_tokens: int | None = None
    agg_usd: float | None = None
    tool_rounds = 0
    tool_calls = 0
    finish_reason: str | None = None
    saw_reasoning = False
    loop_warning = ""
    in_flight: dict[str, Any] = {"committed": True}

    def _check_deadline() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Turn timed out.")

    def _sse_iter(url: str, *, headers: dict[str, str], payload: dict[str, Any]):
        _check_deadline()
        if deadline is not None:
            return _iter_sse_json(url, headers=headers, payload=payload, timeout_s=timeout_s, deadline=deadline)
        return _iter_sse_json(url, headers=headers, payload=payload, timeout_s=timeout_s)

    def _run_bash(name: str, raw_args: str | None, preset: Any) -> tuple[dict[str, Any], str, bool]:
        _check_deadline()
        if deadline is not None:
            return _execute_bash_call(
                name, raw_args, preset, work_dir, on_event, transcript_path=transcript_path, deadline=deadline
            )
        return _execute_bash_call(name, raw_args, preset, work_dir, on_event, transcript_path=transcript_path)

    def _reset_in_flight() -> None:
        in_flight.clear()
        in_flight.update(
            {
                "committed": False,
                "chunks": [],
                "total": None,
                "in": None,
                "out": None,
                "cached": None,
                "cache_write": None,
                "usd": None,
            }
        )

    def _build_partial_result() -> dict[str, Any]:
        p_chunks = list(all_chunks)
        p_tokens = agg_tokens
        p_in = agg_in_tokens
        p_out = agg_out_tokens
        p_cached = agg_cached_tokens
        p_cache_write = agg_cache_write_tokens
        p_usd = agg_usd
        if not in_flight.get("committed", True):
            r_text = "".join(in_flight.get("chunks") or [])
            if r_text.strip():
                if p_chunks and not p_chunks[-1].endswith(("\n", " ", "\t")):
                    p_chunks.append("\n")
                p_chunks.append(r_text)
            r_in = in_flight.get("in")
            r_out = in_flight.get("out")
            r_total = in_flight.get("total")
            if r_total is None and (r_in is not None or r_out is not None):
                r_total = (r_in or 0) + (r_out or 0)
            if r_total is not None:
                p_tokens = (p_tokens or 0) + r_total
            if r_in is not None:
                p_in = (p_in or 0) + r_in
            if r_out is not None:
                p_out = (p_out or 0) + r_out
            if in_flight.get("cached") is not None:
                p_cached = (p_cached or 0) + int(in_flight["cached"])
            if in_flight.get("cache_write") is not None:
                p_cache_write = (p_cache_write or 0) + int(in_flight["cache_write"])
            if in_flight.get("usd") is not None:
                p_usd = (p_usd or 0.0) + float(in_flight["usd"])
        p_reply = "".join(p_chunks).strip()
        p_warning = loop_warning or _empty_reply_warning(p_reply, saw_reasoning=saw_reasoning)
        return {
            "provider": provider,
            "model": f"{provider}:{slug}",
            "reply": p_reply,
            "terminal_reply": terminal_reply,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
            "tokens": p_tokens,
            "input_tokens": p_in,
            "output_tokens": p_out,
            "cached_tokens": p_cached,
            "cache_write_tokens": p_cache_write,
            "usd": p_usd,
            "tool_rounds": tool_rounds,
            "tool_calls": tool_calls,
            "rate_limit_used_pct": None,
            "finish_reason": finish_reason,
            "warning": p_warning,
            "transcript_messages": copy.deepcopy(canonical_messages),
        }

    def _commit_tool_round(
        assistant_msg: dict[str, Any],
        tool_msgs: list[dict[str, Any]],
    ) -> None:
        nonlocal canonical_messages
        if transcript_path is not None:
            raw_now = _read_raw_transcript(transcript_path)
            if raw_now is not None and raw_now != last_raw_transcript:
                parsed = parse_valid_transcript(raw_now)
                if parsed is not None:
                    canonical_messages = parsed
        canonical_messages.append(assistant_msg)
        canonical_messages.extend(tool_msgs)
        _sync_canonical()

    def _emit_usage(
        r_total: int | None,
        r_in: int | None,
        r_out: int | None,
        r_cached: int | None = None,
    ) -> None:
        eff_r_total = r_total
        if eff_r_total is None and (r_in is not None or r_out is not None):
            eff_r_total = (r_in or 0) + (r_out or 0)
        if eff_r_total is not None:
            evt_usage: dict[str, Any] = {
                "type": "usage",
                "total_tokens": (agg_tokens or 0) + eff_r_total,
            }
            if agg_in_tokens is not None or r_in is not None:
                evt_usage["input_tokens"] = (agg_in_tokens or 0) + (r_in or 0)
            if agg_out_tokens is not None or r_out is not None:
                evt_usage["output_tokens"] = (agg_out_tokens or 0) + (r_out or 0)
            if agg_cached_tokens is not None or r_cached is not None:
                evt_usage["cached_tokens"] = (agg_cached_tokens or 0) + (r_cached or 0)
            _emit_event(on_event, evt_usage)

    def _commit_round_usage(
        r_total: int | None,
        r_in: int | None,
        r_out: int | None,
        r_usd: float | None,
        r_cached: int | None = None,
        r_cache_write: int | None = None,
    ) -> None:
        nonlocal agg_tokens, agg_in_tokens, agg_out_tokens, agg_cached_tokens, agg_cache_write_tokens, agg_usd
        eff_r_total = r_total
        if eff_r_total is None and (r_in is not None or r_out is not None):
            eff_r_total = (r_in or 0) + (r_out or 0)
        if eff_r_total is not None:
            agg_tokens = (agg_tokens or 0) + eff_r_total
        if r_in is not None:
            agg_in_tokens = (agg_in_tokens or 0) + r_in
        if r_out is not None:
            agg_out_tokens = (agg_out_tokens or 0) + r_out
        if r_cached is not None:
            agg_cached_tokens = (agg_cached_tokens or 0) + r_cached
        if r_cache_write is not None:
            agg_cache_write_tokens = (agg_cache_write_tokens or 0) + r_cache_write
        if r_usd is not None:
            agg_usd = (agg_usd or 0.0) + r_usd

    def _append_round_text(round_chunks: list[str]) -> str:
        round_text = "".join(round_chunks)
        if round_text.strip():
            if all_chunks and not all_chunks[-1].endswith(("\n", " ", "\t")):
                all_chunks.append("\n")
            all_chunks.append(round_text)
        return round_text

    def _run_provider_loop() -> None:
        nonlocal terminal_reply, tool_rounds, tool_calls, finish_reason, saw_reasoning, loop_warning
        if provider in ("openrouter", "openai_api", "openai_compat"):
            is_or = provider == "openrouter"
            is_compat = provider == "openai_compat"
            if is_compat:
                base_url = _resolve_key(env_path, "OPENAI_COMPAT_BASE_URL")
                url, _ = _compat_endpoints(base_url)
                key = _resolve_key(env_path, "OPENAI_COMPAT_API_KEY")
                headers = {"Authorization": f"Bearer {key}"} if key else {}
            else:
                key = _resolve_key(env_path, "OPENROUTER_API_KEY" if is_or else "OPENAI_API_KEY")
                if not key:
                    raise RuntimeError(f"{'OPENROUTER_API_KEY' if is_or else 'OPENAI_API_KEY'} is not configured.")
                url = "https://openrouter.ai/api/v1/chat/completions" if is_or else "https://api.openai.com/v1/chat/completions"
                headers = {"Authorization": f"Bearer {key}"}
                if is_or:
                    headers.update({"HTTP-Referer": "https://localhost", "X-Title": "Vela CLI"})
            tools_payload = [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": BASH_TOOL_DESCRIPTION,
                        "parameters": BASH_JSON_SCHEMA,
                    },
                }
            ]
            round_idx = 0
            while True:
                _check_deadline()
                if effective_max_rounds > 0 and round_idx >= effective_max_rounds:
                    finish_reason = "max_rounds"
                    loop_warning = f"Reached maximum tool rounds ({effective_max_rounds})."
                    break
                _reset_in_flight()
                round_chunks: list[str] = in_flight["chunks"]
                round_total: int | None = None
                round_in: int | None = None
                round_out: int | None = None
                round_cached: int | None = None
                round_cache_write: int | None = None
                round_usd: float | None = None
                round_finish: str | None = None
                tc_by_index: dict[int, dict[str, Any]] = {}

                req_msgs = _build_openai_messages(canonical_messages, system_prompt)
                if is_or:
                    req_msgs = _apply_openrouter_claude_cache(req_msgs, slug)

                payload: dict[str, Any] = {
                    "model": slug,
                    "messages": req_msgs,
                    "tools": tools_payload,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                if max_tokens is not None:
                    payload["max_tokens"] = max_tokens
                for obj in _sse_iter(url, headers=headers, payload=payload):
                    choices = obj.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta_obj = choices[0].get("delta") or {}
                        if delta_obj.get("reasoning") or delta_obj.get("reasoning_content"):
                            saw_reasoning = True
                            _emit_event(on_event, {"type": "status", "text": "thinking"})
                        delta = delta_obj.get("content")
                        if delta:
                            text = str(delta)
                            round_chunks.append(text)
                            _emit_event(on_event, {"type": "delta", "text": text})
                        for tc in delta_obj.get("tool_calls") or []:
                            if not isinstance(tc, dict):
                                continue
                            raw_idx = tc.get("index")
                            idx = 0 if raw_idx is None else int(raw_idx)
                            entry = tc_by_index.setdefault(idx, {"id": "", "name": "", "arg_parts": []})
                            if tc.get("id"):
                                entry["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    entry["name"] += str(fn["name"])
                                if fn.get("arguments") is not None:
                                    entry["arg_parts"].append(str(fn["arguments"]))
                        fr = choices[0].get("finish_reason")
                        if fr:
                            round_finish = str(fr)
                    usage = obj.get("usage")
                    if isinstance(usage, dict) and usage:
                        if usage.get("total_tokens") is not None:
                            round_total = int(usage["total_tokens"])
                            in_flight["total"] = round_total
                        if usage.get("prompt_tokens") is not None:
                            round_in = int(usage["prompt_tokens"])
                            in_flight["in"] = round_in
                        if usage.get("completion_tokens") is not None:
                            round_out = int(usage["completion_tokens"])
                            in_flight["out"] = round_out
                        ptd = usage.get("prompt_tokens_details")
                        cached_val = ptd.get("cached_tokens") if isinstance(ptd, dict) else None
                        if cached_val is None:
                            cached_val = usage.get("cache_read_input_tokens")
                        if cached_val is None:
                            cached_val = usage.get("cached_tokens")
                        if cached_val is not None:
                            round_cached = int(cached_val)
                            in_flight["cached"] = round_cached
                        cw_val = ptd.get("cache_write_tokens") if isinstance(ptd, dict) else None
                        if cw_val is None:
                            cw_val = usage.get("cache_creation_input_tokens")
                        if cw_val is not None:
                            round_cache_write = int(cw_val)
                            in_flight["cache_write"] = round_cache_write
                        if usage.get("cost") is not None:
                            round_usd = float(usage["cost"])
                            in_flight["usd"] = round_usd
                        _emit_usage(round_total, round_in, round_out, round_cached)

                _commit_round_usage(round_total, round_in, round_out, round_usd, round_cached, round_cache_write)
                round_text = _append_round_text(round_chunks)
                in_flight["committed"] = True
                finish_reason = round_finish
                if not tc_by_index:
                    terminal_reply = round_text.strip()
                    break

                ordered_calls = []
                for idx in sorted(tc_by_index):
                    entry = tc_by_index[idx]
                    ordered_calls.append({
                        "id": entry["id"] or f"call_{round_idx}_{idx}",
                        "name": entry["name"],
                        "arguments": "".join(entry["arg_parts"]),
                    })
                tool_rounds += 1
                tool_calls += len(ordered_calls)
                canonical_tool_calls: list[dict[str, Any]] = []
                round_tool_msgs: list[dict[str, Any]] = []
                for tc in ordered_calls:
                    parsed_args, output, is_err = _run_bash(tc["name"], tc["arguments"], None)
                    tc_args: Any = (
                        tc["arguments"]
                        if (is_err and parsed_args == {} and isinstance(tc["arguments"], str) and tc["arguments"])
                        else parsed_args
                    )
                    canonical_tool_calls.append({
                        "id": tc["id"],
                        "name": tc["name"] or "bash",
                        "arguments": tc_args,
                    })
                    tool_msg: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"] or "bash",
                        "content": output,
                    }
                    if is_err:
                        tool_msg["is_error"] = True
                    round_tool_msgs.append(tool_msg)
                round_assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": round_text,
                    "tool_calls": canonical_tool_calls,
                }
                _commit_tool_round(round_assistant_msg, round_tool_msgs)
                round_idx += 1

        elif provider == "gemini_api":
            key = _resolve_key(env_path, "GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{slug}:streamGenerateContent?alt=sse&key={key}"
            tools_payload = [
                {
                    "functionDeclarations": [
                        {
                            "name": "bash",
                            "description": BASH_TOOL_DESCRIPTION,
                            "parameters": BASH_JSON_SCHEMA,
                        }
                    ]
                }
            ]
            round_idx = 0
            while True:
                _check_deadline()
                if effective_max_rounds > 0 and round_idx >= effective_max_rounds:
                    finish_reason = "max_rounds"
                    loop_warning = f"Reached maximum tool rounds ({effective_max_rounds})."
                    break
                _reset_in_flight()
                round_chunks = in_flight["chunks"]
                round_total = None
                round_in = None
                round_out = None
                round_cached = None
                round_finish = None
                model_parts: list[dict[str, Any]] = []
                function_calls: list[dict[str, Any]] = []

                sys_parts, full_contents = _build_gemini_contents(canonical_messages, system_prompt)
                payload = {"contents": full_contents, "tools": tools_payload}
                if sys_parts:
                    payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
                if max_tokens is not None:
                    payload["generationConfig"] = {"maxOutputTokens": max_tokens}
                for obj in _sse_iter(url, headers={}, payload=payload):
                    fb = obj.get("promptFeedback") or {}
                    if fb.get("blockReason"):
                        round_finish = str(fb["blockReason"])
                    cands = obj.get("candidates") or []
                    if cands and isinstance(cands[0], dict):
                        parts = ((cands[0].get("content") or {}).get("parts")) or []
                        for p in parts:
                            if not isinstance(p, dict):
                                continue
                            if isinstance(p.get("functionCall"), dict):
                                model_parts.append(dict(p))
                                function_calls.append(p["functionCall"])
                            elif p.get("thought"):
                                saw_reasoning = True
                                _emit_event(on_event, {"type": "status", "text": "thinking"})
                            elif p.get("text"):
                                text = str(p["text"])
                                round_chunks.append(text)
                                _emit_event(on_event, {"type": "delta", "text": text})
                                model_parts.append(dict(p))
                        fr = cands[0].get("finishReason")
                        if fr:
                            round_finish = str(fr)
                    um = obj.get("usageMetadata")
                    if isinstance(um, dict) and um:
                        if um.get("totalTokenCount") is not None:
                            round_total = int(um["totalTokenCount"])
                            in_flight["total"] = round_total
                        if um.get("promptTokenCount") is not None:
                            round_in = int(um["promptTokenCount"])
                            in_flight["in"] = round_in
                        if um.get("candidatesTokenCount") is not None:
                            round_out = int(um["candidatesTokenCount"])
                            in_flight["out"] = round_out
                        if um.get("cachedContentTokenCount") is not None:
                            round_cached = int(um["cachedContentTokenCount"])
                            in_flight["cached"] = round_cached
                        _emit_usage(round_total, round_in, round_out, round_cached)

                _commit_round_usage(round_total, round_in, round_out, None, round_cached, None)
                round_text = _append_round_text(round_chunks)
                in_flight["committed"] = True
                finish_reason = round_finish
                if not function_calls:
                    terminal_reply = round_text.strip()
                    break

                tool_rounds += 1
                tool_calls += len(function_calls)
                canonical_tool_calls = []
                round_tool_msgs = []
                for fc_idx, fc in enumerate(function_calls):
                    fc_name = str(fc.get("name") or "") or "bash"
                    tc_id = str(fc.get("id") or f"gem_{round_idx}_{fc_idx}")
                    parsed_args, output, is_err = _run_bash(fc_name, None, fc.get("args"))
                    canonical_tool_calls.append({
                        "id": tc_id,
                        "name": fc_name,
                        "arguments": parsed_args if isinstance(parsed_args, dict) else {},
                    })
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fc_name,
                        "content": output,
                    }
                    if is_err:
                        tool_msg["is_error"] = True
                    round_tool_msgs.append(tool_msg)
                round_assistant_msg = {
                    "role": "assistant",
                    "content": round_text,
                    "tool_calls": canonical_tool_calls,
                    "gemini_parts": model_parts,
                }
                _commit_tool_round(round_assistant_msg, round_tool_msgs)
                round_idx += 1

        elif provider == "anthropic_api":
            key = _resolve_key(env_path, "ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
            thinking_budget = _resolve_thinking_budget(env_path)
            tools_payload = [
                {
                    "name": "bash",
                    "description": BASH_TOOL_DESCRIPTION,
                    "input_schema": BASH_JSON_SCHEMA,
                }
            ]
            round_idx = 0
            while True:
                _check_deadline()
                if effective_max_rounds > 0 and round_idx >= effective_max_rounds:
                    finish_reason = "max_rounds"
                    loop_warning = f"Reached maximum tool rounds ({effective_max_rounds})."
                    break
                _reset_in_flight()
                round_chunks = in_flight["chunks"]
                round_raw_in: int | None = None
                round_in = None
                round_out = None
                round_cached = None
                round_cache_write = None
                round_finish = None
                tool_blocks: dict[int, dict[str, Any]] = {}
                tool_order: list[int] = []
                last_tool_idx: int | None = None
                thinking_blocks: dict[int, dict[str, Any]] = {}
                thinking_order: list[int] = []
                last_thinking_idx: int | None = None

                sys_parts, full_msgs = _build_anthropic_messages(canonical_messages, system_prompt)
                sys_blocks, cached_tools, cached_msgs = _apply_anthropic_cache_breakpoints(
                    sys_parts, tools_payload, full_msgs
                )
                payload = {
                    "model": slug,
                    "max_tokens": max_tokens if max_tokens is not None else DEFAULT_ANTHROPIC_MAX_TOKENS,
                    "messages": cached_msgs,
                    "tools": cached_tools,
                    "stream": True,
                }
                if sys_blocks:
                    payload["system"] = sys_blocks
                if thinking_budget is not None:
                    payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
                    payload["max_tokens"] = max(payload["max_tokens"], thinking_budget + 1024)

                for obj in _sse_iter("https://api.anthropic.com/v1/messages", headers=headers, payload=payload):
                    etype = obj.get("type")
                    if etype == "content_block_start":
                        cb = obj.get("content_block") or {}
                        if isinstance(cb, dict):
                            cb_type = cb.get("type")
                            if cb_type == "tool_use":
                                raw_idx = obj.get("index")
                                idx = len(tool_blocks) if raw_idx is None else int(raw_idx)
                                tool_blocks[idx] = {
                                    "id": str(cb.get("id") or f"tu_{round_idx}_{idx}"),
                                    "name": str(cb.get("name") or ""),
                                    "preset_input": cb.get("input") if cb.get("input") else None,
                                    "json_parts": [],
                                }
                                if idx not in tool_order:
                                    tool_order.append(idx)
                                last_tool_idx = idx
                            elif cb_type == "thinking":
                                raw_idx = obj.get("index")
                                idx = len(thinking_blocks) if raw_idx is None else int(raw_idx)
                                thinking_blocks[idx] = {
                                    "type": "thinking",
                                    "thinking_parts": [str(cb["thinking"])] if cb.get("thinking") else [],
                                    "signature_parts": [str(cb["signature"])] if cb.get("signature") else [],
                                }
                                if idx not in thinking_order:
                                    thinking_order.append(idx)
                                last_thinking_idx = idx
                                saw_reasoning = True
                                _emit_event(on_event, {"type": "status", "text": "thinking"})
                            elif cb_type == "redacted_thinking":
                                raw_idx = obj.get("index")
                                idx = len(thinking_blocks) if raw_idx is None else int(raw_idx)
                                thinking_blocks[idx] = {
                                    "type": "redacted_thinking",
                                    "data": str(cb.get("data") or ""),
                                }
                                if idx not in thinking_order:
                                    thinking_order.append(idx)
                                last_thinking_idx = idx
                                saw_reasoning = True
                                _emit_event(on_event, {"type": "status", "text": "thinking"})
                    elif etype == "content_block_delta":
                        delta_obj = obj.get("delta") or {}
                        dtype = delta_obj.get("type")
                        if dtype == "thinking_delta":
                            saw_reasoning = True
                            _emit_event(on_event, {"type": "status", "text": "thinking"})
                            raw_idx = obj.get("index")
                            idx = last_thinking_idx if raw_idx is None else int(raw_idx)
                            t_part = delta_obj.get("thinking")
                            if idx is not None and t_part is not None:
                                if idx not in thinking_blocks:
                                    thinking_blocks[idx] = {
                                        "type": "thinking",
                                        "thinking_parts": [],
                                        "signature_parts": [],
                                    }
                                    thinking_order.append(idx)
                                if thinking_blocks[idx].get("type") == "thinking":
                                    thinking_blocks[idx]["thinking_parts"].append(str(t_part))
                                last_thinking_idx = idx
                        elif dtype == "signature_delta":
                            raw_idx = obj.get("index")
                            idx = last_thinking_idx if raw_idx is None else int(raw_idx)
                            s_part = delta_obj.get("signature")
                            if idx is not None and idx in thinking_blocks and s_part is not None:
                                if thinking_blocks[idx].get("type") == "thinking":
                                    thinking_blocks[idx]["signature_parts"].append(str(s_part))
                        elif dtype == "text_delta" and delta_obj.get("text"):
                            text = str(delta_obj["text"])
                            round_chunks.append(text)
                            _emit_event(on_event, {"type": "delta", "text": text})
                        elif dtype == "input_json_delta":
                            raw_idx = obj.get("index")
                            idx = last_tool_idx if raw_idx is None else int(raw_idx)
                            pj = delta_obj.get("partial_json")
                            if idx is not None and idx in tool_blocks and pj is not None:
                                tool_blocks[idx]["json_parts"].append(str(pj))
                    elif etype == "message_start":
                        u = ((obj.get("message") or {}).get("usage")) or {}
                        if isinstance(u, dict):
                            if u.get("input_tokens") is not None:
                                round_raw_in = int(u["input_tokens"])
                            if u.get("cache_read_input_tokens") is not None:
                                round_cached = int(u["cache_read_input_tokens"])
                                in_flight["cached"] = round_cached
                            if u.get("cache_creation_input_tokens") is not None:
                                round_cache_write = int(u["cache_creation_input_tokens"])
                                in_flight["cache_write"] = round_cache_write
                            if u.get("output_tokens") is not None:
                                round_out = int(u["output_tokens"])
                                in_flight["out"] = round_out
                            if round_raw_in is not None or round_cached is not None or round_cache_write is not None:
                                in_flight["in"] = (round_raw_in or 0) + (round_cached or 0) + (round_cache_write or 0)
                    elif etype == "message_delta":
                        sr = (obj.get("delta") or {}).get("stop_reason")
                        if sr:
                            round_finish = str(sr)
                        u = obj.get("usage") or {}
                        if isinstance(u, dict):
                            if u.get("input_tokens") is not None:
                                round_raw_in = int(u["input_tokens"])
                            if u.get("cache_read_input_tokens") is not None:
                                round_cached = int(u["cache_read_input_tokens"])
                                in_flight["cached"] = round_cached
                            if u.get("cache_creation_input_tokens") is not None:
                                round_cache_write = int(u["cache_creation_input_tokens"])
                                in_flight["cache_write"] = round_cache_write
                            if u.get("output_tokens") is not None:
                                round_out = int(u["output_tokens"])
                                in_flight["out"] = round_out
                        if round_raw_in is not None or round_cached is not None or round_cache_write is not None:
                            round_in = (round_raw_in or 0) + (round_cached or 0) + (round_cache_write or 0)
                            in_flight["in"] = round_in
                        if (round_in or 0) + (round_out or 0) > 0:
                            _emit_usage(None, round_in, round_out, round_cached)

                if round_raw_in is not None or round_cached is not None or round_cache_write is not None:
                    round_in = (round_raw_in or 0) + (round_cached or 0) + (round_cache_write or 0)
                _commit_round_usage(None, round_in, round_out, None, round_cached, round_cache_write)
                round_text = _append_round_text(round_chunks)
                in_flight["committed"] = True
                finish_reason = round_finish
                if not tool_order:
                    terminal_reply = round_text.strip()
                    break

                tool_rounds += 1
                tool_calls += len(tool_order)
                canonical_thinking: list[dict[str, Any]] = []
                for idx in thinking_order:
                    tb_think = thinking_blocks[idx]
                    if tb_think.get("type") == "redacted_thinking":
                        canonical_thinking.append({
                            "type": "redacted_thinking",
                            "data": tb_think.get("data") or "",
                        })
                    else:
                        canonical_thinking.append({
                            "type": "thinking",
                            "thinking": "".join(tb_think["thinking_parts"]),
                            "signature": "".join(tb_think["signature_parts"]),
                        })
                canonical_tool_calls = []
                round_tool_msgs = []
                for idx in tool_order:
                    tb = tool_blocks[idx]
                    raw_json = "".join(tb["json_parts"])
                    parsed_args, output, is_err = _run_bash(tb["name"], raw_json, tb["preset_input"])
                    canonical_tool_calls.append({
                        "id": tb["id"],
                        "name": tb["name"] or "bash",
                        "arguments": parsed_args,
                    })
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tb["id"],
                        "name": tb["name"] or "bash",
                        "content": output,
                    }
                    if is_err:
                        tool_msg["is_error"] = True
                    round_tool_msgs.append(tool_msg)
                round_assistant_msg = {
                    "role": "assistant",
                    "content": round_text,
                    "tool_calls": canonical_tool_calls,
                }
                if canonical_thinking:
                    round_assistant_msg["thinking"] = canonical_thinking
                _commit_tool_round(round_assistant_msg, round_tool_msgs)
                round_idx += 1

    try:
        _run_provider_loop()
    except TurnExecutionError:
        raise
    except KeyboardInterrupt as exc:
        raise TurnExecutionError("interrupted", partial_result=_build_partial_result(), interrupted=True) from exc
    except Exception as exc:
        raise TurnExecutionError(
            str(exc) or exc.__class__.__name__,
            partial_result=_build_partial_result(),
            interrupted=False,
        ) from exc

    reply = "".join(all_chunks).strip()
    warning = loop_warning or _empty_reply_warning(reply, saw_reasoning=saw_reasoning)
    return {
        "reply": reply,
        "terminal_reply": terminal_reply,
        "tokens": agg_tokens,
        "input_tokens": agg_in_tokens,
        "output_tokens": agg_out_tokens,
        "cached_tokens": agg_cached_tokens,
        "cache_write_tokens": agg_cache_write_tokens,
        "tool_rounds": tool_rounds,
        "tool_calls": tool_calls,
        "usd": agg_usd,
        "rate_limit_used_pct": None,
        "finish_reason": finish_reason,
        "warning": warning,
        "transcript_messages": copy.deepcopy(canonical_messages),
    }


def stream_model_messages(
    model_spec: str,
    messages: list[dict[str, Any]],
    env_path: Path,
    system_prompt: str = "",
    cwd: Path | str | None = None,
    sandbox: str = "yolo",
    on_event: Callable[[dict[str, Any]], None] | None = None,
    codex_session: CodexAppServerSession | None = None,
    timeout_s: float = 0.0,
    transcript_path: Path | None = None,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """Stream multi-turn response events from any supported provider."""
    _ = sandbox
    provider, slug = _resolve_provider_and_slug(model_spec, env_path)
    work_dir = Path(cwd) if cwd else BASE_DIR
    t0 = time.monotonic()
    billing = "oauth" if provider in ("chatgpt_oauth", "google_oauth") else "api_key"

    def _enrich_partial(raw: dict[str, Any] | None) -> dict[str, Any]:
        partial = dict(raw or {})
        partial["provider"] = provider
        partial["model"] = f"{provider}:{slug}"
        partial["elapsed_ms"] = int((time.monotonic() - t0) * 1000)
        partial.setdefault("reply", "")
        partial.setdefault(
            "terminal_reply",
            "" if partial.get("transcript_messages") is not None else partial.get("reply", ""),
        )
        partial.setdefault("tokens", None)
        partial.setdefault("input_tokens", None)
        partial.setdefault("output_tokens", None)
        partial.setdefault("cached_tokens", None)
        partial.setdefault("cache_write_tokens", None)
        partial["usd"] = 0.0 if billing == "oauth" else partial.get("usd")
        partial.setdefault("tool_rounds", 0)
        partial.setdefault("tool_calls", 0)
        partial.setdefault("finish_reason", None)
        partial.setdefault("warning", "")
        partial.setdefault("transcript_messages", None)
        return partial

    try:
        if provider == "chatgpt_oauth":
            own_session = codex_session is None
            sess = codex_session or CodexAppServerSession(cwd=work_dir, timeout_s=timeout_s, transcript_path=transcript_path)
            sess.set_context(cwd=work_dir, transcript_path=transcript_path)
            # If thread already lives and history ends with user prompt, send only latest user input.
            if sess.thread_id and sess.model_slug == slug and sess.base_instructions == system_prompt.strip() and messages and messages[-1].get("role") == "user":
                latest_text = str(messages[-1].get("content") or "")
                img_notes = _format_image_notes(messages[-1])
                prompt_text = "\n".join([p for p in (latest_text, *img_notes) if p]) if img_notes else latest_text
            else:
                prompt_text = format_messages_for_cli(messages, system_prompt="")
            try:
                res = sess.run_turn(
                    slug,
                    prompt_text,
                    base_instructions=system_prompt.strip(),
                    on_event=on_event,
                    timeout_s=timeout_s,
                )
            finally:
                if own_session:
                    sess.close()
        elif provider == "google_oauth":
            cli_prompt = format_messages_for_cli(messages, system_prompt="")
            res = _stream_google_oauth(
                slug,
                cli_prompt,
                cwd=work_dir,
                system_prompt=system_prompt,
                on_event=on_event,
                timeout_s=timeout_s,
                transcript_path=transcript_path,
            )
        else:
            _emit_event(on_event, {"type": "status", "text": "thinking"})
            res = _stream_sse_api(
                provider,
                slug,
                messages,
                env_path,
                system_prompt=system_prompt,
                on_event=on_event,
                timeout_s=timeout_s,
                cwd=work_dir,
                transcript_path=transcript_path,
                max_rounds=max_rounds,
            )
    except TurnExecutionError as exc:
        raise TurnExecutionError(
            str(exc),
            partial_result=_enrich_partial(exc.partial_result),
            interrupted=exc.interrupted,
        ) from (exc.__cause__ or exc)
    except KeyboardInterrupt as exc:
        raise TurnExecutionError("interrupted", partial_result=_enrich_partial(None), interrupted=True) from exc
    except Exception as exc:
        raise TurnExecutionError(
            str(exc) or exc.__class__.__name__,
            partial_result=_enrich_partial(None),
            interrupted=False,
        ) from exc

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return {
        "ok": True,
        "provider": provider,
        "model": f"{provider}:{slug}",
        "reply": res.get("reply") or "",
        "terminal_reply": res["terminal_reply"] if "terminal_reply" in res else (res.get("reply") or ""),
        "elapsed_ms": elapsed_ms,
        "billing": billing,
        "tokens": res.get("tokens"),
        "input_tokens": res.get("input_tokens"),
        "output_tokens": res.get("output_tokens"),
        "cached_tokens": res.get("cached_tokens"),
        "cache_write_tokens": res.get("cache_write_tokens"),
        "tool_rounds": res.get("tool_rounds", 0),
        "tool_calls": res.get("tool_calls", 0),
        "usd": 0.0 if billing == "oauth" else res.get("usd"),
        "rate_limit_used_pct": res.get("rate_limit_used_pct"),
        "finish_reason": res.get("finish_reason"),
        "warning": res.get("warning") or "",
        "transcript_messages": res.get("transcript_messages"),
    }
