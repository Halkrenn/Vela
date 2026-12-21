from __future__ import annotations
import base64
import hashlib
import html
import json
import os
import queue
import re
import secrets
import shutil
import signal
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
MAX_TOOL_ROUNDS = 64
AGY_FREEHAND_AGENT_BODY = (
    "---\n"
    "name: vela-freehand\n"
    "description: Minimal Vela freehand agent with shell execution only.\n"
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


def _kill_process_tree(proc: Any) -> str:
    """Terminate a subprocess and its descendants, draining stdout without hanging."""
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
            try:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(pid)],
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                    timeout=5.0,
                    creationflags=NO_WINDOW,
                )
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            proc.kill()
        except OSError:
            pass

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


def _run_bash_tool(
    command: str,
    cwd: Path,
    timeout_seconds: Any = 120,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> str:
    """Run a shell command in cwd with timeout, event emission, and output truncation."""
    _emit_event(on_event, {"type": "tool_start", "command": command.strip()})
    timeout = _clamp_bash_timeout(timeout_seconds)
    bash_bin = find_bash_bin()
    is_win = _is_windows()
    if bash_bin:
        cmd = [bash_bin, "-lc", command]
    elif is_win:
        cmd = ["powershell.exe", "-NoProfile", "-Command", command]
    else:
        cmd = ["/bin/sh", "-c", command]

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
            creationflags=NO_WINDOW,
            start_new_session=(not is_win),
        )
    except OSError as exc:
        return f"[error launching command: {exc}]\n[exit_code: -1]"

    timed_out = False
    try:
        output, _ = proc.communicate(timeout=timeout)
        rc = proc.returncode if isinstance(proc.returncode, int) else 0
    except subprocess.TimeoutExpired:
        timed_out = True
        output = _kill_process_tree(proc)
        rc = -1
    except KeyboardInterrupt:
        _kill_process_tree(proc)
        raise

    text = output or ""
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


def _provider_fingerprint(pid: str, env_path: Path) -> str:
    if pid == "chatgpt_oauth":
        auth = Path.home() / ".codex" / "auth.json"
        return str(auth.stat().st_mtime) if auth.exists() else "none"
    if pid == "google_oauth":
        return "oauth"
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

    with ThreadPoolExecutor(max_workers=6) as pool:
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


def format_messages_for_cli(messages: list[dict[str, str]], system_prompt: str = "") -> str:
    """Format conversation history into a clean prompt string for CLI-backed OAuth models."""
    cleaned = [
        {"role": str(m.get("role") or "user").strip().lower(), "content": str(m.get("content") or "").strip()}
        for m in messages
        if str(m.get("content") or "").strip()
    ]
    if not system_prompt.strip() and len(cleaned) == 1 and cleaned[0]["role"] == "user":
        return cleaned[0]["content"]
    parts: list[str] = []
    if system_prompt.strip():
        parts.append(system_prompt.strip())
    for msg in cleaned:
        role = msg["role"]
        label = "User" if role == "user" else ("Assistant" if role == "assistant" else role.capitalize())
        parts.append(f"{label}: {msg['content']}")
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


def _resolve_provider_and_slug(model_spec: str, env_path: Path) -> tuple[str, str]:
    spec = model_spec.strip()
    known = {"chatgpt_oauth", "google_oauth", "openrouter", "openai_api", "gemini_api", "anthropic_api"}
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
        timeout_s: float = 600.0,
        *,
        sandbox: str = "yolo",
    ) -> None:
        _ = sandbox
        self.cwd = Path(cwd) if cwd else BASE_DIR
        self.timeout_s = timeout_s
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

    def set_context(self, cwd: Path | str | None = None, sandbox: str | None = None) -> None:
        """Update cwd; resets the thread when cwd changes so Codex applies it. Legacy sandbox arg is ignored."""
        _ = sandbox
        if cwd is not None and Path(cwd) != self.cwd:
            self.cwd = Path(cwd)
            self.thread_id = None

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
        _emit_event(on_event, {"type": "status", "text": "thinking"})
        tid = self._ensure_thread(model_slug, base_instructions=base_instructions)
        turn_res = self._request(
            "turn/start",
            {"threadId": tid, "input": [{"type": "text", "text": user_text}]},
            timeout=20.0,
        )
        turn_obj = turn_res.get("turn") or {}
        self._active_turn_id = str(turn_obj.get("id") or "") or None

        chunks: list[str] = []
        total_tokens: int | None = None
        input_tokens: int | None = None
        output_tokens: int | None = None
        rate_limit_used_pct: int | None = None
        finish_reason: str | None = None
        saw_reasoning = False
        deadline = time.monotonic() + effective_timeout
        changes = {}

        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.interrupt_turn()
                    raise TimeoutError(f"Codex turn timed out after {effective_timeout:.0f}s.")
                try:
                    msg = self._notifs.get(timeout=min(0.2, remaining))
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
                        saw_reasoning = True
                        _emit_event(on_event, {"type": "status", "text": "thinking"})
                    elif itype == "commandExecution":
                        cmd = _clean_shell_command(str(item.get("command") or ""))
                        if cmd:
                            _emit_event(on_event, {"type": "tool_start", "command": cmd})
                        _emit_event(on_event, {"type": "status", "text": "working"})
                    elif itype == "agentMessage":
                        phase = str(item.get("phase") or "")
                        _emit_event(
                            on_event,
                            {"type": "status", "text": "working" if phase == "commentary" else "responding"},
                        )
                elif method == "item/agentMessage/delta":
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
        except KeyboardInterrupt:
            self.interrupt_turn()
            raise
        finally:
            self._active_turn_id = None

        reply = "".join(chunks).strip()
        return {
            "reply": reply,
            "tokens": total_tokens,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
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


def _ensure_agy_freehand_agent(agents_dir: Path | None = None) -> str | None:
    """Write the static stripped-down vela-freehand AGY agent profile and return its name."""
    target_dir = Path(agents_dir) if agents_dir is not None else (Path.home() / ".gemini" / "config" / "agents")
    target_path = target_dir / "vela-freehand.md"
    try:
        existing: str | None = None
        if target_path.exists():
            try:
                existing = target_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                existing = None
        if existing != AGY_FREEHAND_AGENT_BODY:
            _atomic_write_text(target_path, AGY_FREEHAND_AGENT_BODY)
        return "vela-freehand"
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
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Stream Google OAuth (`agy --output-format stream-json`) token deltas."""
    _ = sandbox
    agy_bin = find_agy_bin()
    if not agy_bin:
        raise RuntimeError("agy CLI not found on PATH for Google OAuth.")
    agent_name = (
        _ensure_agy_freehand_agent(agents_dir=agents_dir)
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
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=NO_WINDOW,
    )
    out_q: queue.Queue[str | None] = queue.Queue()
    err_lines: list[str] = []

    def _pump() -> None:
        assert proc.stdout is not None
        try:
            for line in iter(proc.stdout.readline, ""):
                out_q.put(line)
        finally:
            out_q.put(None)

    def _pump_err() -> None:
        if proc.stderr is None:
            return
        for raw_err in iter(proc.stderr.readline, ""):
            cleaned = ANSI_RE.sub("", raw_err).strip()
            if cleaned:
                err_lines.append(cleaned)
                if len(err_lines) > 20:
                    del err_lines[0]

    threading.Thread(target=_pump, daemon=True).start()
    err_thread = threading.Thread(target=_pump_err, daemon=True)
    err_thread.start()
    chunks: list[str] = []
    failed = False
    error_detail = ""
    finish_reason: str | None = None
    saw_reasoning = False
    tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    deadline = time.monotonic() + timeout_s

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.terminate()
                raise TimeoutError(f"agy timed out after {timeout_s:.0f}s.")
            try:
                raw = out_q.get(timeout=min(0.2, remaining))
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
                        _emit_event(on_event, evt_usage)
                if not chunks:
                    fallback_text = res_obj.get("response") or res_obj.get("text")
                    if fallback_text:
                        text = str(fallback_text)
                        chunks.append(text)
                        _emit_event(on_event, {"type": "delta", "text": text})
    except KeyboardInterrupt:
        try:
            proc.terminate()
        except Exception:
            pass
        raise

    rc = proc.wait(timeout=10.0)
    err_thread.join(timeout=1.0)
    stderr_tail = " | ".join(err_lines[-3:])[:500]
    reply = "".join(chunks).strip()
    if rc != 0 or failed:
        details = [d for d in (error_detail, stderr_tail) if d]
        detail_msg = f": {' — '.join(details)}" if details else ""
        base = f"agy exited with code {rc}" if rc else "agy reported a failed turn"
        raise RuntimeError(f"{base}{detail_msg}")
    return {
        "reply": reply,
        "tokens": tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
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
):
    """Yield parsed JSON objects from a Server-Sent Events POST response."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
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


def parse_valid_transcript(raw_text: str | None) -> list[dict[str, str]] | None:
    """Parse and validate a non-empty transcript JSON list of user/assistant messages."""
    if not raw_text:
        return None
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or not data:
        return None
    out: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            return None
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            return None
        role_norm = role.strip().lower()
        if role_norm not in ("user", "assistant"):
            return None
        if not content.strip():
            if role_norm == "assistant":
                continue
            return None
        out.append({"role": role_norm, "content": content})
    return out or None


def load_valid_transcript(path: Path | None) -> list[dict[str, str]] | None:
    """Load and validate a non-empty transcript JSON list of user/assistant messages."""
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
    )
    return parsed, out, False


def _build_anthropic_messages(
    messages: list[dict[str, str]],
    system_prompt: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    sys_parts = [system_prompt.strip()] if system_prompt.strip() else []
    api_msgs: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            if not system_prompt.strip():
                sys_parts.append(content)
            continue
        mapped_role = "assistant" if role == "assistant" else "user"
        if api_msgs and api_msgs[-1]["role"] == mapped_role:
            api_msgs[-1]["content"] += "\n\n" + content
        else:
            api_msgs.append({"role": mapped_role, "content": content})
    if api_msgs and api_msgs[0]["role"] == "assistant":
        api_msgs.insert(0, {"role": "user", "content": "[conversation summary]"})
    return sys_parts, api_msgs


def _build_gemini_contents(
    messages: list[dict[str, str]],
    system_prompt: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    sys_parts = [system_prompt.strip()] if system_prompt.strip() else []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            if not system_prompt.strip():
                sys_parts.append(content)
            continue
        mapped_role = "model" if role == "assistant" else "user"
        if contents and contents[-1]["role"] == mapped_role:
            contents[-1]["parts"][0]["text"] += "\n\n" + content
        else:
            contents.append({"role": mapped_role, "parts": [{"text": content}]})
    if contents and contents[0]["role"] == "model":
        contents.insert(0, {"role": "user", "parts": [{"text": "[conversation summary]"}]})
    return sys_parts, contents


def _stream_sse_api(
    provider: str,
    slug: str,
    messages: list[dict[str, str]],
    env_path: Path,
    system_prompt: str = "",
    on_event: Callable[[dict[str, Any]], None] | None = None,
    timeout_s: float = 600.0,
    cwd: Path | None = None,
    transcript_path: Path | None = None,
) -> dict[str, Any]:
    """Stream SSE text deltas, bash tool loops, and usage from API providers."""
    if provider not in ("openrouter", "openai_api", "gemini_api", "anthropic_api"):
        raise ValueError(f"Unsupported provider: {provider}")

    work_dir = Path(cwd) if cwd else BASE_DIR
    base_messages: list[dict[str, str]] = list(messages)
    active_suffix: list[dict[str, Any]] = []
    last_raw_transcript = _read_raw_transcript(transcript_path)
    reloaded_transcript: list[dict[str, str]] | None = None

    all_chunks: list[str] = []
    agg_tokens: int | None = None
    agg_in_tokens: int | None = None
    agg_out_tokens: int | None = None
    agg_usd: float | None = None
    finish_reason: str | None = None
    saw_reasoning = False
    loop_warning = ""

    def _maybe_reload_transcript() -> None:
        nonlocal base_messages, last_raw_transcript, reloaded_transcript
        if transcript_path is None:
            return
        raw_now = _read_raw_transcript(transcript_path)
        if raw_now is None or raw_now == last_raw_transcript:
            return
        last_raw_transcript = raw_now
        parsed = parse_valid_transcript(raw_now)
        if parsed is not None:
            base_messages = parsed
            reloaded_transcript = parsed

    def _emit_usage(r_total: int | None, r_in: int | None, r_out: int | None) -> None:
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
            _emit_event(on_event, evt_usage)

    def _commit_round_usage(
        r_total: int | None,
        r_in: int | None,
        r_out: int | None,
        r_usd: float | None,
    ) -> None:
        nonlocal agg_tokens, agg_in_tokens, agg_out_tokens, agg_usd
        eff_r_total = r_total
        if eff_r_total is None and (r_in is not None or r_out is not None):
            eff_r_total = (r_in or 0) + (r_out or 0)
        if eff_r_total is not None:
            agg_tokens = (agg_tokens or 0) + eff_r_total
        if r_in is not None:
            agg_in_tokens = (agg_in_tokens or 0) + r_in
        if r_out is not None:
            agg_out_tokens = (agg_out_tokens or 0) + r_out
        if r_usd is not None:
            agg_usd = (agg_usd or 0.0) + r_usd

    def _append_round_text(round_chunks: list[str]) -> str:
        round_text = "".join(round_chunks)
        if round_text.strip():
            if all_chunks and not all_chunks[-1].endswith(("\n", " ", "\t")):
                all_chunks.append("\n")
            all_chunks.append(round_text)
        return round_text

    if provider in ("openrouter", "openai_api"):
        is_or = provider == "openrouter"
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
        for round_idx in range(MAX_TOOL_ROUNDS):
            round_chunks: list[str] = []
            round_total: int | None = None
            round_in: int | None = None
            round_out: int | None = None
            round_usd: float | None = None
            round_finish: str | None = None
            tc_by_index: dict[int, dict[str, Any]] = {}

            payload: dict[str, Any] = {
                "model": slug,
                "messages": _normalize_chat_messages(base_messages, system_prompt=system_prompt) + active_suffix,
                "tools": tools_payload,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            for obj in _iter_sse_json(url, headers=headers, payload=payload, timeout_s=timeout_s):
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
                    if usage.get("prompt_tokens") is not None:
                        round_in = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        round_out = int(usage["completion_tokens"])
                    if usage.get("cost") is not None:
                        round_usd = float(usage["cost"])
                    _emit_usage(round_total, round_in, round_out)

            _commit_round_usage(round_total, round_in, round_out, round_usd)
            round_text = _append_round_text(round_chunks)
            finish_reason = round_finish
            if not tc_by_index:
                break

            ordered_calls = []
            for idx in sorted(tc_by_index):
                entry = tc_by_index[idx]
                ordered_calls.append({
                    "id": entry["id"] or f"call_{round_idx}_{idx}",
                    "name": entry["name"],
                    "arguments": "".join(entry["arg_parts"]),
                })
            active_suffix.append({
                "role": "assistant",
                "content": round_text if round_text else None,
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments"]},
                    }
                    for tc in ordered_calls
                ],
            })
            for tc in ordered_calls:
                _, output, _ = _execute_bash_call(tc["name"], tc["arguments"], None, work_dir, on_event)
                active_suffix.append({"role": "tool", "tool_call_id": tc["id"], "content": output})
            _maybe_reload_transcript()
        else:
            loop_warning = f"Reached maximum tool rounds ({MAX_TOOL_ROUNDS})."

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
        for _round_idx in range(MAX_TOOL_ROUNDS):
            round_chunks = []
            round_total = None
            round_in = None
            round_out = None
            round_finish = None
            model_parts: list[dict[str, Any]] = []
            function_calls: list[dict[str, Any]] = []

            sys_parts, contents = _build_gemini_contents(base_messages, system_prompt)
            if contents and active_suffix and contents[-1]["role"] == active_suffix[0]["role"]:
                merged_first = {**active_suffix[0], "parts": contents[-1]["parts"] + active_suffix[0]["parts"]}
                full_contents = contents[:-1] + [merged_first] + active_suffix[1:]
            else:
                full_contents = contents + active_suffix
            payload = {"contents": full_contents, "tools": tools_payload}
            if sys_parts:
                payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
            for obj in _iter_sse_json(url, headers={}, payload=payload, timeout_s=timeout_s):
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
                    if um.get("promptTokenCount") is not None:
                        round_in = int(um["promptTokenCount"])
                    if um.get("candidatesTokenCount") is not None:
                        round_out = int(um["candidatesTokenCount"])
                    _emit_usage(round_total, round_in, round_out)

            _commit_round_usage(round_total, round_in, round_out, None)
            _append_round_text(round_chunks)
            finish_reason = round_finish
            if not function_calls:
                break

            response_parts: list[dict[str, Any]] = []
            for fc in function_calls:
                fc_name = str(fc.get("name") or "")
                _, output, _ = _execute_bash_call(fc_name, None, fc.get("args"), work_dir, on_event)
                resp_body: dict[str, Any] = {
                    "name": fc_name or "bash",
                    "response": {"output": output},
                }
                if fc.get("id"):
                    resp_body["id"] = fc["id"]
                response_parts.append({"functionResponse": resp_body})
            active_suffix.append({"role": "model", "parts": model_parts})
            active_suffix.append({"role": "user", "parts": response_parts})
            _maybe_reload_transcript()
        else:
            loop_warning = f"Reached maximum tool rounds ({MAX_TOOL_ROUNDS})."

    elif provider == "anthropic_api":
        key = _resolve_key(env_path, "ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        tools_payload = [
            {
                "name": "bash",
                "description": BASH_TOOL_DESCRIPTION,
                "input_schema": BASH_JSON_SCHEMA,
            }
        ]
        for round_idx in range(MAX_TOOL_ROUNDS):
            round_chunks = []
            round_in = None
            round_out = None
            round_finish = None
            tool_blocks: dict[int, dict[str, Any]] = {}
            tool_order: list[int] = []
            last_tool_idx: int | None = None

            sys_parts, api_msgs = _build_anthropic_messages(base_messages, system_prompt)
            if api_msgs and active_suffix and api_msgs[-1]["role"] == active_suffix[0]["role"]:
                prev_content = api_msgs[-1]["content"]
                next_content = active_suffix[0]["content"]
                prev_blocks = [{"type": "text", "text": prev_content}] if isinstance(prev_content, str) else list(prev_content)
                next_blocks = [{"type": "text", "text": next_content}] if isinstance(next_content, str) else list(next_content)
                merged_first = {**active_suffix[0], "content": prev_blocks + next_blocks}
                full_msgs = api_msgs[:-1] + [merged_first] + active_suffix[1:]
            else:
                full_msgs = api_msgs + active_suffix
            payload = {
                "model": slug,
                "max_tokens": 4096,
                "messages": full_msgs,
                "tools": tools_payload,
                "stream": True,
            }
            if sys_parts:
                payload["system"] = "\n\n".join(sys_parts)
            for obj in _iter_sse_json("https://api.anthropic.com/v1/messages", headers=headers, payload=payload, timeout_s=timeout_s):
                etype = obj.get("type")
                if etype == "content_block_start":
                    cb = obj.get("content_block") or {}
                    if isinstance(cb, dict) and cb.get("type") == "tool_use":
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
                elif etype == "content_block_delta":
                    delta_obj = obj.get("delta") or {}
                    dtype = delta_obj.get("type")
                    if dtype == "thinking_delta":
                        saw_reasoning = True
                        _emit_event(on_event, {"type": "status", "text": "thinking"})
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
                    if u.get("input_tokens") is not None:
                        round_in = int(u["input_tokens"])
                elif etype == "message_delta":
                    sr = (obj.get("delta") or {}).get("stop_reason")
                    if sr:
                        round_finish = str(sr)
                    u = obj.get("usage") or {}
                    if u.get("input_tokens") is not None:
                        round_in = int(u["input_tokens"])
                    if u.get("output_tokens") is not None:
                        round_out = int(u["output_tokens"])
                    if (round_in or 0) + (round_out or 0) > 0:
                        _emit_usage(None, round_in, round_out)

            _commit_round_usage(None, round_in, round_out, None)
            round_text = _append_round_text(round_chunks)
            finish_reason = round_finish
            if not tool_order:
                break

            assistant_content: list[dict[str, Any]] = []
            if round_text:
                assistant_content.append({"type": "text", "text": round_text})
            tool_result_blocks: list[dict[str, Any]] = []
            for idx in tool_order:
                tb = tool_blocks[idx]
                raw_json = "".join(tb["json_parts"])
                parsed_args, output, is_err = _execute_bash_call(
                    tb["name"], raw_json, tb["preset_input"], work_dir, on_event
                )
                assistant_content.append({
                    "type": "tool_use",
                    "id": tb["id"],
                    "name": tb["name"],
                    "input": parsed_args,
                })
                result_block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": tb["id"],
                    "content": output,
                }
                if is_err:
                    result_block["is_error"] = True
                tool_result_blocks.append(result_block)
            active_suffix.append({"role": "assistant", "content": assistant_content})
            active_suffix.append({"role": "user", "content": tool_result_blocks})
            _maybe_reload_transcript()
        else:
            loop_warning = f"Reached maximum tool rounds ({MAX_TOOL_ROUNDS})."

    reply = "".join(all_chunks).strip()
    warning = loop_warning or _empty_reply_warning(reply, saw_reasoning=saw_reasoning)
    return {
        "reply": reply,
        "tokens": agg_tokens,
        "input_tokens": agg_in_tokens,
        "output_tokens": agg_out_tokens,
        "usd": agg_usd,
        "rate_limit_used_pct": None,
        "finish_reason": finish_reason,
        "warning": warning,
        "transcript_messages": reloaded_transcript,
    }


def stream_model_messages(
    model_spec: str,
    messages: list[dict[str, str]],
    env_path: Path,
    system_prompt: str = "",
    cwd: Path | str | None = None,
    sandbox: str = "yolo",
    on_event: Callable[[dict[str, Any]], None] | None = None,
    codex_session: CodexAppServerSession | None = None,
    timeout_s: float = 600.0,
    transcript_path: Path | None = None,
) -> dict[str, Any]:
    """Stream multi-turn response events from any supported provider."""
    _ = sandbox
    provider, slug = _resolve_provider_and_slug(model_spec, env_path)
    work_dir = Path(cwd) if cwd else BASE_DIR
    t0 = time.monotonic()

    if provider == "chatgpt_oauth":
        own_session = codex_session is None
        sess = codex_session or CodexAppServerSession(cwd=work_dir, timeout_s=timeout_s)
        sess.set_context(cwd=work_dir)
        # If thread already lives and history ends with user prompt, send only latest user input.
        if sess.thread_id and sess.model_slug == slug and sess.base_instructions == system_prompt.strip() and messages and messages[-1].get("role") == "user":
            prompt_text = str(messages[-1].get("content") or "")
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
        res = _stream_google_oauth(slug, cli_prompt, cwd=work_dir, system_prompt=system_prompt, on_event=on_event, timeout_s=timeout_s)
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
        )

    billing = "oauth" if provider in ("chatgpt_oauth", "google_oauth") else "api_key"
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return {
        "ok": True,
        "provider": provider,
        "model": f"{provider}:{slug}",
        "reply": res.get("reply") or "",
        "elapsed_ms": elapsed_ms,
        "billing": billing,
        "tokens": res.get("tokens"),
        "input_tokens": res.get("input_tokens"),
        "output_tokens": res.get("output_tokens"),
        "usd": 0.0 if billing == "oauth" else res.get("usd"),
        "rate_limit_used_pct": res.get("rate_limit_used_pct"),
        "finish_reason": res.get("finish_reason"),
        "warning": res.get("warning") or "",
        "transcript_messages": res.get("transcript_messages"),
    }
