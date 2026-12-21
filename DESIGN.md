# Vela design

Vela runs independently of any project. The current working directory belongs to the session; provider settings belong to the launcher installation or the file selected with `--env`.

- **`vela.py`** owns the session loop, model selection, ~130-word Freehand runtime prompt (`build_freehand_prompt`), per-turn telemetry meter (`format_runtime_meter`), atomic `transcript.json` lifecycle, early-stop/empty-reply warnings, and streaming turn display.
- **`vela_terminal.py`** draws the full-screen ANSI banner, live quota/balance footer, and `/` command picker; redirected streams automatically fall back to the plain line prompt.
- **`vela_commands.py`** keeps local command parsing, help search, snapshots, and exports together. Local commands never enter the model stream. `/plan` and `/review` prepend advisory prompt guidance without disabling shell inspection.
- **`providers.py`** handles credential management, PKCE/CLI OAuth login, model discovery, quota checks, the cross-platform `bash` tool runner (`find_bash_bin`, `_run_bash_tool`, `_kill_process_tree`), the multi-round SSE `bash` tool loop (`_stream_sse_api` up to `MAX_TOOL_ROUNDS = 64`), live transcript validation (`parse_valid_transcript` / `load_valid_transcript`), and stripped-down YOLO OAuth adapters (`CodexAppServerSession` and `_stream_google_oauth`).
- **`vela.bat`** is the Windows entry point and launches `vela.py` without changing the caller's working directory.
- **`package_vela.py`** builds a clean release folder containing only runtime files, excluding `.env`, `.vela_state.json`, tests, and `__pycache__`.

## Freehand + Pi execution model

Every provider runs always-YOLO with no `/mode`, `--mode`, `/persist`, or approval gates:

- **API providers (`openrouter`, `openai_api`, `gemini_api`, `anthropic_api`)** receive only the minimal Freehand prompt and a single `bash(command, timeout_seconds)` schema (`1`–`86400`s). `_run_bash_tool` probes `bash` on Windows (falling back to `powershell.exe -NoProfile -Command` if absent or blocked), caps output at 30,000 characters (head + tail), and terminates the full process tree on timeout or `KeyboardInterrupt`. Gemini `functionCall` echoes preserve raw `part` dictionaries (including `thoughtSignature`).
- **ChatGPT OAuth (`chatgpt_oauth`)** reuses a warm `codex app-server` thread configured with `baseInstructions` (replacing Codex's default system prompt), `sandbox: "danger-full-access"`, `approvalPolicy: "never"`, and `config: {"mcp_servers": {}}`, declining any unsolicited approval RPCs without prompting.
- **Google OAuth (`google_oauth`)** atomically writes a static `run_command`-only profile at `~/.gemini/config/agents/vela-freehand.md` (safe across concurrent sessions) and runs `agy --disable-slash-commands --dangerously-skip-permissions --agent vela-freehand --output-format stream-json`, passing dynamic workspace/transcript/meter context in `-p` while draining `stderr` concurrently.

## Editable `transcript.json` and runtime meter

Active turns lazily write `~/.vela-cli/runtime/transcript-<pid>-<id>.json` via temp-file + `os.replace` and delete it on `/new` or `close()`. Between tool rounds and at turn completion, Vela reloads the file if modified and valid (`user`/`assistant` entries with non-UTF-8 or corrupt writes ignored safely), coalesces consecutive same-role messages for strict alternating APIs (Anthropic and Gemini), resets any warm Codex thread when history changes, and permits saving/resuming model-pruned transcripts in `/save` and `/resume`.

From turn 2 onward, `format_runtime_meter` injects turn count, context size, last `(in / out)` token usage, cumulative session tokens/cost, and elapsed time—appended to `system_prompt` for stateless calls and prepended to the latest user turn on warm Codex threads so `baseInstructions` stays stable.
