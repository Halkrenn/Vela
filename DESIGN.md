# Vela design

Vela runs independently of any project. The current working directory belongs to the session; provider settings belong to the launcher installation or the file selected with `--env`.

- **`vela.py`** owns the session loop, model selection, static ~150-word runtime prompt (`build_runtime_prompt`), Turn 1 header (`format_session_header`), per-turn telemetry meter (`format_runtime_meter`), atomic `transcript.json` lifecycle, live streaming `tool_output` / `tool_end` preview, early-stop warnings, headless runner (`run_headless`), and CLI flags (`-p`/`--prompt`, `--output-format`, `--timeout`, `--max-rounds`, `--transcript-out`, `--image`).
- **`vela_terminal.py`** draws the full-screen ANSI banner, live quota/balance footer, and `/` command picker; redirected streams automatically fall back to the plain line prompt.
- **`vela_commands.py`** keeps local command parsing, help search, image attachment queueing (`/attach`), snapshots, and exports together. Local commands never enter the model stream. `/plan` and `/review` prepend advisory prompt guidance without disabling shell inspection.
- **`providers.py`** handles credential management (including `openai_compat:` via `OPENAI_COMPAT_BASE_URL` and optional `OPENAI_COMPAT_API_KEY`), PKCE/CLI OAuth login, model discovery, quota checks, the cross-platform streaming `bash` tool runner (`find_bash_bin`, `_run_bash_tool`, `_kill_process_tree`), the multi-round SSE loop (`_stream_sse_api`, unlimited by default), prompt-cache breakpoints, Anthropic extended thinking replay, live transcript validation/sanitization (`parse_valid_transcript`, `load_valid_transcript`, `_sanitize_canonical_messages`), lazy image encoding (`validate_image_path`, `load_image_attachment`), `TurnExecutionError` partial telemetry propagation, and stripped-down YOLO OAuth adapters (`CodexAppServerSession` and `_stream_google_oauth`).
- **`vela.bat`** is the Windows entry point and launches `vela.py` without changing the caller's working directory.
- **`package_vela.py`** builds a clean release folder containing only runtime files, excluding `.env`, `.vela_state.json`, tests, and `__pycache__`.

## Minimal shell execution model

Every provider runs always-YOLO with no `/mode`, `--mode`, `/persist`, or approval gates:

- **API providers (`openrouter`, `openai_api`, `gemini_api`, `anthropic_api`, `openai_compat`)** receive only the static runtime prompt and a single `bash(command, timeout_seconds)` schema (`1`–`86400`s). `_stream_sse_api` defaults to unlimited tool rounds (`DEFAULT_MAX_TOOL_ROUNDS = 0`, overridable via `--max-rounds` or `VELA_MAX_ROUNDS`) and enforces optional hard wall-clock deadlines (`--timeout`) across rounds and in-flight commands. `_run_bash_tool` probes `bash` on Windows (falling back to `powershell.exe -NoProfile -Command`), exports `VELA_CWD` and `VELA_TRANSCRIPT`, streams live `tool_output` / `tool_end` events, caps final output at 30,000 characters (head + tail), and terminates the full process tree on timeout or `KeyboardInterrupt`. Gemini `functionCall` echoes preserve raw `part` dictionaries (including `thoughtSignature`).
- **OpenAI-compatible API (`openai_compat`)** normalizes `OPENAI_COMPAT_BASE_URL` into `/chat/completions` and `/models` endpoints (`_compat_endpoints`), sending `Authorization: Bearer ...` only when `OPENAI_COMPAT_API_KEY` is set. `/login compat` persists both settings in `.env`; `/logout compat` clears them.
- **ChatGPT OAuth (`chatgpt_oauth`)** reuses a warm `codex app-server` thread configured with `baseInstructions` (replacing Codex's default system prompt), `sandbox: "danger-full-access"`, `approvalPolicy: "never"`, `config: {"mcp_servers": {}}`, and `VELA_CWD` / `VELA_TRANSCRIPT` in its environment, declining unsolicited approval RPCs without prompting.
- **Google OAuth (`google_oauth`)** atomically writes a static `run_command`-only profile at `~/.gemini/config/agents/vela-shell.md` (safe across concurrent sessions) and runs `agy --disable-slash-commands --dangerously-skip-permissions --agent vela-shell --output-format stream-json`, passing dynamic context in `-p`, exporting `VELA_CWD` / `VELA_TRANSCRIPT`, and draining `stderr` concurrently.

## Static prompt, prefix caching & thinking

`build_runtime_prompt()` returns a static, byte-for-byte identical ~150-word system prompt across every turn and session—no dynamic paths or counters mutate `system_prompt`. Instead:

- Turn 1 persists `[session: cwd=<path> | os=<os> | transcript=<path>]` on the first user turn (`format_session_header`).
- Turn 2+ persists `[runtime: turn=... | context_chars=... | last=... tok (in [cached] / out) | session=... | cost=... | elapsed=...]` on the user turn (`format_runtime_meter`), keeping the system prefix immutable for both stateless APIs and warm Codex threads.
- **Anthropic caching (`anthropic_api:`):** `_apply_anthropic_cache_breakpoints` places up to 3 `cache_control: {"type": "ephemeral"}` markers (system block, last tool definition, last non-thinking content block of the newest message).
- **OpenRouter Claude caching (`openrouter:anthropic/*`):** `_apply_openrouter_claude_cache` places up to 2 ephemeral markers (system message and newest non-system message).
- **Output tokens & extended thinking:** `_resolve_max_tokens` reads `VELA_MAX_TOKENS` across API providers and defaults `anthropic_api` to `16384` (`DEFAULT_ANTHROPIC_MAX_TOKENS`). Anthropic replays stored `thinking` / `redacted_thinking` blocks on tool turns and enables extended thinking when `VELA_THINKING_BUDGET` is set to a positive integer (raising `max_tokens` to at least `budget_tokens + 1024`).

## Full-context `transcript.json`, sanitization & attachments

Active turns lazily write `~/.vela-cli/runtime/transcript-<pid>-<id>.json` via temp-file + `os.replace` and delete it on `/new` or `close()`. The canonical schema stores `user` (with optional `images: [{"path", "mime"}]`), `assistant` (with optional `tool_calls`, `thinking`, `gemini_parts`), and `tool` (`tool_call_id`, `name`, `content`, optional `is_error`) entries, remaining backwards compatible with plain `{"role": "user"|"assistant", "content": "..."}` snapshots.

- **Mid-turn pruning & recovery:** Between tool rounds and at turn completion, Vela reloads `transcript.json` if modified and valid (ignoring corrupt or non-UTF-8 writes). `_sanitize_canonical_messages` drops orphaned tool calls/results so strict APIs stay valid after partial edits, coalesces consecutive same-role messages where required (Anthropic and Gemini), and resets any warm Codex thread when history changes.
- **Lazy multimodal images:** `validate_image_path` restricts attachments to PNG, JPEG, WebP, and GIF files up to 20 MB (`MAX_IMAGE_BYTES`) and persists only `{"path", "mime"}` in transcripts and `/save` snapshots. `load_image_attachment` base64-encodes files lazily for API requests; CLI OAuth backends receive `[attached image: <path>]` path notes.

## Headless execution & partial telemetry

`run_headless` executes one turn non-interactively for `-p`/`--prompt` (including `-p -`) and piped non-TTY stdin, supporting `--output-format text|json|stream-json`, `--timeout`, `--max-rounds`, `--transcript-out`, and repeatable `--image`. `stream-json` emits live `status`, `tool_start`, `tool_output`, `tool_end`, `delta`, and `usage` NDJSON events followed by a final `{"type": "result", ...}` object. `stream_model_messages` wraps errors and `KeyboardInterrupt` in `TurnExecutionError` with enriched partial telemetry (`reply`, token/cache counts, `usd`, `tool_rounds`, `tool_calls`, `elapsed_ms`, `finish_reason`, `warning`, `transcript_messages`), mapped to exit codes `0` (ok), `1` (error), and `130` (interrupted).
