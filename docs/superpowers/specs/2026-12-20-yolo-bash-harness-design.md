# Vela Freehand + Pi Harness Design

## Intent and Why

Vela is a minimalist harness for model intelligence—modeled after Microsoft Research's **Freehand** (*"The Bitter Lesson Comes to Agent Harnesses"*) and **Pi**. Instead of caging frontier models inside rigid workflows, 20-tool schemas, fixed timeouts, hidden compaction, or approval popups, Vela gives the model four lightweight primitives and stays out of the way. Users connect an account or API key (`/login`), pick a model (`/models`), and immediately work—YOLO always, with zero setup slash commands.

## Goals, Non-Goals, and Anti-Goals

### Goals
1. **~200-Word Non-Prescriptive Runtime Prompt:** Describe only the runtime environment (`cwd`, OS, `bash` tool with dynamic timeout, `transcript.json` path, and status meter), leaving all workflow, verification, and context-management choices to the model (*"Nothing else is decided for you"*).
2. **Single `bash(command, timeout_seconds)` Tool Loop:** Native stdlib multi-round `bash` tool loop across `openrouter`, `openai_api`, `gemini_api`, and `anthropic_api`, where the model chooses `timeout_seconds` (`1`–`86400`, default `120`).
3. **Editable Memory (`transcript.json`):** Persist the live conversation history as a JSON file (`<data_dir>/transcript.json` or per-session file under `data_dir`) exposed to the model. Reload it after tool execution / turns so the model can inspect, summarize, or prune its own context via `bash`.
4. **Model-Visible Runtime Meter:** Feed a concise one-line telemetry readout (turn number, context size, input/output tokens, cumulative session tokens/cost, elapsed time) back to the model each turn, and display input/output token breakdown in the terminal meter.
5. **Stripped-Down Always-YOLO OAuth Subscriptions:**
   - **ChatGPT (`chatgpt_oauth` via `codex app-server`):** Pass `baseInstructions` (replacing Codex's heavy default system prompt with Vela's ~200-word Freehand prompt), `config: {"mcp_servers": {}}`, `"sandbox": "danger-full-access"`, and `"approvalPolicy": "never"`, with zero interactive approval prompts.
   - **Google (`google_oauth` via `agy`):** Write/ensure a minimal user-level custom agent (`~/.gemini/config/agents/vela-freehand.md`) restricted to `tools: [run_command]` with Vela's ~200-word Freehand prompt body, and invoke `agy` with `--agent vela-freehand --dangerously-skip-permissions --disable-slash-commands` (falling back gracefully without `--agent` if writing the agent file fails). Increase `stderr_tail` cap to 500 characters.

### Non-Goals
- Dedicated file/search tools (`read`, `write`, `edit`, `grep`, `glob`).
- Third-party Python packages (`openai`, `anthropic`, `litellm`, etc.).
- Scraping internal `codex`/`agy` OAuth tokens to spoof undocumented backend endpoints (violates provider ToS and risks account restrictions).

### Anti-Goals
- Prescriptive workflow prompts (`TASK_PROMPT` and `VELA_DONE` / `VELA_BLOCKED` / `VELA_CONTINUE` markers).
- Permission modes (`/mode`, `--mode`, `read-only` / `workspace-write`) or interactive command/file approval prompts.
- Running `agy` with `--sandbox` or `--mode plan` in headless mode.

## Constraints
- **Python 3.10+ stdlib only** and clean `package_vela.py` packaging.
- **Cross-platform (`windows-latest` and `ubuntu-latest`):** Resolve `bash` via `PATH` or standard Windows Git Bash paths (`C:\Program Files\Git\bin\bash.exe`, `C:\Program Files (x86)\Git\bin\bash.exe`, `%LOCALAPPDATA%\Programs\Git\bin\bash.exe`), falling back to `powershell.exe -NoProfile -Command` on Windows or `/bin/sh -c` on POSIX if `bash` is absent.
- **Keep user workspaces clean:** Store `transcript.json` under `self.data_dir` (e.g., `<data_dir>/active/transcript-<pid>-<id>.json`), never inside the user's project directory.

## Approaches Considered

1. **Pure stdlib Freehand loop (`bash` + `transcript.json` + meter + ~200-word prompt) + stripped-down official OAuth CLIs (`codex` `baseInstructions`, `agy --agent vela-freehand`) (Chosen):**
   Gives API/OpenRouter models a ~300-token raw HTTP Freehand environment and strips default persona/tool bloat from `codex` and `agy` using documented, ban-safe CLI overrides.
2. **4-tool Pi parity (`bash`, `read`, `write`, `edit`) (Rejected):**
   Adds extra tool schemas and harness decisions Freehand intentionally removes.
3. **Unofficial OAuth token scraping over raw HTTP (Rejected):**
   Violates provider ToS (especially Google Antigravity) and risks account flags/bans.

## Architecture and Component Details

### 1. Commands and Always-YOLO Stance (`vela.py`, `vela_commands.py`, `vela_terminal.py`)
- Remove `/mode`, `permissions` alias, `--mode` CLI flag, and `/persist` + `TASK_PROMPT` (`VELA_DONE` / `VELA_BLOCKED` / `VELA_CONTINUE`), since every turn runs autonomously with multi-round `bash` in YOLO mode.
- `/plan` and `/review` prepend their concise focus prefixes (`"Plan only. Do not change files..."` / `"Review only..."`) with full `bash` access to inspect the workspace.
- Banner, `/status`, `/context`, and `vela_terminal.py` footer reflect always-on `bash` capability and drop `read-only` / `workspace-write` / `text only` labels.

### 2. Freehand Runtime Prompt & Meter Injection (`vela.py`)
- Build a ~150–200 word runtime system prompt dynamically per turn containing:
  - Workspace directory (`cwd`), OS platform, and `transcript.json` file path.
  - `bash(command, timeout_seconds)` usage notes (model chooses `timeout_seconds` between `1` and `86400`).
  - Editable `transcript.json` schema (`[{"role": "user"|"assistant", "content": "..."}]`) and note that edits made via `bash` take effect immediately for context management.
  - Latest runtime meter line (`turn`, `context_chars`, last `in/out/total` tokens, cumulative session tokens/cost, last elapsed seconds).
  - Closing statement: *"Nothing else is decided for you. How you approach the task, verify your work, and manage your context are yours to decide."*

### 3. Editable `transcript.json` Lifecycle (`vela.py`, `providers.py`)
- Maintain a per-session `transcript_path` under `self.data_dir / "runtime"` (created lazily on first turn, deleted on `close()`).
- Write `self.messages` to `transcript_path` before invoking `stream_model_messages`.
- Pass `transcript_path` into `stream_model_messages`:
  - Inside `_stream_sse_api`, if a `bash` command modifies `transcript_path` (detected via mtime/content check) and it parses as a valid non-empty JSON list of `{"role": "user"|"assistant", "content": str}` items, reload the conversation prefix from disk before subsequent rounds while preserving the active turn's pending tool exchange, and return `"messages"` (if modified) so `VelaSession` syncs `self.messages` at end of turn before appending the final assistant reply and re-syncing `transcript_path`.
  - Commands like `/new`, `/undo`, `/trim`, `/resume` overwrite `transcript_path` (when active) to stay in sync.

### 4. Single `bash` Tool & Multi-Round SSE Loop (`providers.py`)
- Tool schema:
  - `name`: `"bash"`
  - `description`: `"Execute a bash command in the workspace directory."`
  - `parameters`: `command` (`string`, required), `timeout_seconds` (`integer`, optional, `1`–`86400`, default `120`).
- `_run_bash_tool(command, cwd, timeout_seconds)`:
  - Clamps `timeout_seconds` to `[1, 86400]` (default `120`, capped by remaining overall turn `timeout_s` if smaller, with overall turn `timeout_s` raised or respectful of explicit long `timeout_seconds`).
  - Emits `{"type": "tool_start", "command": command}` before running.
  - Captures stdout + stderr, bounds output cleanly (e.g., 30,000 chars preserving head + tail with `[... truncated N chars ...]`), and appends `[exit_code: N]` (or `[timed out after Ns]`).
- `_stream_sse_api` loops up to `MAX_TOOL_ROUNDS = 64`:
  - **OpenRouter / OpenAI:** Streams `delta.content` and accumulates `delta.tool_calls` by `index`; appends assistant `tool_calls` message + `role: "tool"` outputs and repeats until no `tool_calls` are emitted.
  - **Anthropic:** Streams `text_delta` / `thinking_delta` and accumulates `tool_use` + `input_json_delta`; appends assistant `content` blocks + user `tool_result` blocks when `stop_reason == "tool_use"` and repeats. (Increase streaming `max_tokens` only where safe or keep `4096` / `8192`? Keep `4096` default for broad Claude model compatibility.)
  - **Gemini API:** Streams non-thought `text` parts and collects `functionCall` parts (preserving `thoughtSignature` / raw part fields returned by Gemini 2.5+/3+/4+ thinking models on `functionCall` parts!); appends model `parts` + user `functionResponse` parts and repeats.
- Sum `total_tokens`, `input_tokens`, `output_tokens`, and `usd` across rounds in a turn.

### 5. Stripped-Down YOLO OAuth (`providers.py`)
- **Codex (`CodexAppServerSession`):**
  - `_ensure_thread(model_slug, base_instructions)`: sends `"sandbox": "danger-full-access"`, `"approvalPolicy": "never"`, `"ephemeral": True`, `"baseInstructions": base_instructions`, and `"config": {"mcp_servers": {}}` to `thread/start`. Remove `confirm` approval callback logic from `VelaSession._turn`.
  - When `transcript.json` is edited mid-session (or `/undo`/`/trim` runs), reset the Codex thread so the next turn replays the edited history.
- **Antigravity (`_stream_google_oauth`):**
  - Helper `_ensure_agy_freehand_agent(system_prompt: str) -> str | None`: writes `~/.gemini/config/agents/vela-freehand.md` with YAML frontmatter (`name: vela-freehand`, `description: Minimal Freehand bash agent for Vela CLI`, `tools: [run_command]`) and `system_prompt` body; returns `"vela-freehand"` on success or `None` on `OSError`.
  - Command: `[agy_bin, "--disable-slash-commands", "--dangerously-skip-permissions", *(["--agent", agent_name] if agent_name else []), "--output-format", "stream-json", "--model", slug, "-p", prompt]`.
  - When `--agent vela-freehand` is used, pass only the conversation messages in `-p` (avoiding duplicating `system_prompt` in both the agent file and `-p`).
  - Extract `input_tokens` and `output_tokens` alongside `total_tokens` from `result.usage` when present, and keep `stderr_tail` up to 500 characters.

### 6. Terminal Meter (`vela.py`)
- Display `[4.0s • 310 tok (286 in / 24 out) • session: 310 tok]` when `input_tokens` and `output_tokens` are reported (falling back to `310 tok` when only `total_tokens` is reported), plus optional `$cost` or quota `%` when present.

## Left to the Builder
- Exact wording of the ~200-word prompt and meter formatting details.
- Exact output-truncation head/tail split and helper structure in `providers.py`.
