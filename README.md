![Vela](assets/vela.svg)

[![Build and tests](https://github.com/Halkrenn/Vela/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/Halkrenn/Vela/actions/workflows/build.yml)
[![Python 3.10 or newer](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![Release downloads](https://img.shields.io/github/downloads/Halkrenn/Vela/total?label=release%20downloads)](https://github.com/Halkrenn/Vela/releases)
[![GitHub stars](https://img.shields.io/github/stars/Halkrenn/Vela?style=flat)](https://github.com/Halkrenn/Vela/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/Halkrenn/Vela)](https://github.com/Halkrenn/Vela/commits/main/)

Vela is a minimalist, zero-dependency CLI harness for model intelligence. Connect your subscription, API key, or local OpenAI-compatible server, pick a model, and work directly with `bash` out of the box—no setup slash commands, bloated tool suites, or approval popups.

*The model is the wind. Vela is the sail that catches it.*

## Quick start

**Python 3.10+** · Zero third-party Python packages

~~~sh
git clone https://github.com/Halkrenn/Vela.git
cd Vela
python vela.py
~~~

Or download the latest release zip from [Releases](https://github.com/Halkrenn/Vela/releases) and extract it. On Windows, double-click `vela.bat` or run `python vela.py` (`--cwd <folder>`, `--model <provider:slug>`, `--env <path>`, `--commands`).

1. Run `/login` to connect OpenRouter, ChatGPT, Google Gemini, or an OpenAI-compatible API—or [set an API key](#providers).
2. Run `/models` and pick a model by number (or run `/model <provider:slug>`).
3. Type what you want built, debugged, or explored.

Type `/` to open the command menu. Keep typing to filter it, use ↑ and ↓ to move, and press Enter to choose. Tab fills in a command so you can add arguments. Esc closes the menu. Press Page Up or Page Down to scroll through the conversation.

The bottom bar shows the active account's quota or OpenRouter balance (refreshed in the background every ~90 seconds; run `/usage` to check reported session tokens, cached tokens, cost, and quota).

## How the harness works

Vela stays out of the model's way and exposes four primitives across every session:

1. **Static ~150-word non-prescriptive runtime prompt:** Byte-for-byte identical across turns and sessions to maximize provider prefix caching (*"Nothing else is decided for you"*). Dynamic workspace and transcript paths are exported as `VELA_CWD` and `VELA_TRANSCRIPT` (`$env:VELA_CWD` / `$env:VELA_TRANSCRIPT` in PowerShell) and included once in the Turn 1 `[session: cwd=... | os=... | transcript=...]` header.
2. **Single `bash(command, timeout_seconds)` tool with live streaming:** Models run shell commands directly in the workspace, choose per-command `timeout_seconds` (`1`–`86400`, default `120`), and run unlimited tool rounds per turn by default (`--max-rounds` / `VELA_MAX_ROUNDS`, `0` = unlimited) with unlimited turn timeout by default (`--timeout`, `0` = unlimited). Live stdout/stderr streams via `tool_output` / `tool_end` events (interactive view caps each command's preview at 20 lines / 2,000 chars); final output returned to the model is bounded to 30,000 characters (head + tail). Timed-out or interrupted (`Ctrl+C`) commands terminate their full process tree. On Windows, Vela probes `bash` (including Git Bash) and falls back automatically to `powershell.exe -NoProfile -Command`.
3. **Full-context editable memory (`transcript.json`):** Active chats write their canonical transcript atomically to `~/.vela-cli/runtime/transcript-<pid>-<id>.json` (never inside your project), including `user`, `assistant` (with `tool_calls`, extended `thinking`, and Gemini `gemini_parts`), and `tool` result entries plus path-only image metadata. The model can inspect, summarize, or prune that file via `bash` to manage its own context window; Vela validates, reloads edits between rounds and turns, sanitizes orphaned tool call/result pairs, ignores malformed writes, and remains backwards compatible with plain `{"role", "content"}` snapshots.
4. **Prompt caching, runtime meter & early-stop diagnostics:** From turn 2 onward, Vela persists a one-line `[runtime: turn=... | context_chars=... | last=... tok (in [cached] / out) | session=... | cost=... | elapsed=...]` meter on the user turn (never mutating `system_prompt`) and reports cached tokens when provided. Direct Anthropic (`anthropic_api:`) and OpenRouter Claude (`openrouter:anthropic/*`) calls automatically attach `cache_control: {"type": "ephemeral"}` breakpoints; Anthropic replays extended thinking blocks and supports `VELA_THINKING_BUDGET`. Truncated, filtered, or reasoning-only empty replies print explicit `[warning]` diagnostics with the provider's `finish_reason` or `stderr`.

> [!WARNING]
> **Use trusted workspaces.** Vela runs always-YOLO by default with no confirmation prompts. Models can inspect, edit, and execute commands directly in the current workspace folder.

## Headless & benchmark mode

Run single prompts non-interactively with `-p` / `--prompt` (or pass `-p -` / pipe stdin):

~~~sh
# Plain text reply (tool commands stream to stderr)
python vela.py --model openrouter:anthropic/claude-sonnet-4 -p "List failing tests and fix them"

# Read prompt from stdin and emit structured JSON with telemetry + transcript
echo "Summarize this repo" | python vela.py --model openai_compat:qwen2.5-coder -p - --output-format json --transcript-out run.json

# Stream NDJSON events (status, tool_start, tool_output, tool_end, delta, usage, result) with hard limits
python vela.py --model anthropic_api:claude-sonnet-4-20250514 --timeout 300 --max-rounds 40 --image screenshot.png --output-format stream-json -p "Diagnose the UI bug"
~~~

| Flag | Default | Description |
| --- | --- | --- |
| `-p`, `--prompt <text>` | *(interactive)* | Run one prompt non-interactively; `-` reads from stdin. Redirected non-TTY stdin also activates headless mode. |
| `--output-format <fmt>` | `text` | `text` (plain reply), `json` (single summary object with telemetry and `transcript`), or `stream-json` (live NDJSON events ending with `{"type": "result", ...}`). |
| `--timeout <seconds>` | `0` | Hard wall-clock turn timeout across rounds and in-flight `bash` commands (`0` = unlimited). |
| `--max-rounds <count>` | `0` | Maximum tool rounds per turn (`0` = unlimited; also configurable via `VELA_MAX_ROUNDS`). |
| `--transcript-out <path>` | *(none)* | Write the final canonical transcript JSON to this path in headless mode. |
| `--image <path>` | *(none)* | Attach an image file path (repeatable; PNG/JPEG/WebP/GIF, up to 20 MB each). |

Headless exit codes are `0` (success), `1` (error), and `130` (interrupted). Errors and interruptions preserve accumulated partial telemetry (`reply`, token/cache counts, `usd`, `tool_rounds`, `tool_calls`, `elapsed_ms`, `finish_reason`, `warning`, and `transcript`) in `json` / `stream-json` output and `--transcript-out`.

## Providers

Every provider runs in always-YOLO mode with shell execution in the session folder:

- **Direct HTTP APIs (`openrouter`, `openai_api`, `gemini_api`, `anthropic_api`, `openai_compat`):** Raw SSE streaming directly against the model endpoint with only Vela's static prompt and the single `bash` tool.
- **OpenAI-Compatible (`openai_compat`):** Connects Ollama, vLLM, LM Studio, DeepSeek, Groq, Azure, LiteLLM, or any OpenAI Chat Completions server via `OPENAI_COMPAT_BASE_URL` (optional `OPENAI_COMPAT_API_KEY`). Use `/login compat` and `/logout compat`. If a server does not auto-advertise models on `/models`, select a slug directly with `/model openai_compat:<slug>`.
- **ChatGPT OAuth (`chatgpt_oauth` via Codex CLI):** Drives `codex app-server` with `baseInstructions` (replacing Codex's default prompt), `sandbox: "danger-full-access"`, `approvalPolicy: "never"`, and empty `mcp_servers`.
- **Google OAuth (`google_oauth` via Antigravity `agy` CLI):** Launches `agy` with `--dangerously-skip-permissions`, `--disable-slash-commands`, and a minimal `~/.gemini/config/agents/vela-shell.md` profile restricted to `run_command`.

<details>
<summary>Connection options, API keys, and environment variables</summary>

| Connection | Setup | Model prefix |
| --- | --- | --- |
| OpenRouter | `/login` (browser PKCE or key paste) or `OPENROUTER_API_KEY` | `openrouter:` |
| ChatGPT | Codex CLI and `/login chatgpt` | `chatgpt_oauth:` |
| Google | Antigravity CLI (`agy`) and `/login google` | `google_oauth:` |
| OpenAI-Compatible | `/login compat` or `OPENAI_COMPAT_BASE_URL` (+ optional `OPENAI_COMPAT_API_KEY`) | `openai_compat:` |
| OpenAI | `OPENAI_API_KEY` | `openai_api:` |
| Gemini | `GEMINI_API_KEY` | `gemini_api:` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic_api:` |

| Optional runtime variable | Default | Description |
| --- | --- | --- |
| `VELA_MAX_ROUNDS` | `0` | Default max tool rounds per turn (`0` = unlimited). Overridden by `--max-rounds`. |
| `VELA_MAX_TOKENS` | `16384` (Anthropic) / unset (other APIs) | Max output tokens sent to API providers when set to a positive integer. |
| `VELA_THINKING_BUDGET` | unset | Enables Anthropic extended thinking (`budget_tokens`); raises `max_tokens` to at least `budget_tokens + 1024`. |

Set keys and runtime variables in your environment or a local `.env` beside `vela.py`. Keep secrets out of chat and Git. Use `/model provider:slug` to select a model directly. Bare names default to OpenRouter.

</details>

## Image attachments

Attach local images interactively with `/attach <path>` or headlessly with `--image <path>`:

- `/attach <path>` validates and queues an image for the next user turn (supports PNG, JPEG, WebP, and GIF up to 20 MB).
- `/attach` lists pending attachments; `/attach clear` removes them.
- Transcripts and saved snapshots store only lightweight `{"path", "mime"}` references—API providers lazily base64-encode files at request time, and CLI OAuth providers receive `[attached image: <path>]` path notes.

## Everyday commands

| Task | Commands |
| --- | --- |
| Accounts and models | `/login [provider]` · `/logout [provider]` · `/models [filter]` · `/model [provider:slug]` |
| Model shortcuts | `/favorite <name>` · `/favorites` · `/use <name>` |
| Workspace | `/cwd [folder]` · `/status` · `/doctor` |
| Local Git changes | `/diff` · `/diff staged` *(local only—never sent to a model)* |
| Advisory prompts | `/plan <task>` · `/review <focus>` *(prepends do-not-edit guidance while keeping `bash` inspection)* |
| Images & multiline | `/attach [path\|clear]` · `/paste`, then `/send` or `/cancel` |
| Usage and history | `/context` · `/usage` · `/history [count]` |
| Chat controls | `/retry` · `/undo` · `/trim <count>` · `/new` |
| Snapshots & export | `/save <name>` · `/sessions` · `/resume <name>` · `/export <name>` |
| Help & exit | `/` · `/help [search]` · `/exit` |

**Save before switching models or folders.** Either change starts a fresh chat. Press **Ctrl+C** to interrupt an active turn and terminate any running command. `/retry` resends the last user prompt (which may repeat tool actions and incur charges); `/undo` removes the last exchange from chat without reverting disk edits.

<details>
<summary>Where Vela stores your data</summary>

- **`.vela_state.json`** (beside `vela.py`): remembers the last selected model.
- **`.env`** (beside `vela.py`, optional): stores configured API keys, `OPENAI_COMPAT_BASE_URL`, and optional runtime variables locally.
- **`~/.vela-cli/sessions/`**, **`exports/`**, **`favorites/`**: saved JSON chat snapshots (including canonical tool/image history or model-pruned transcripts), Markdown exports, and model bookmarks.
- **`~/.vela-cli/runtime/`**: temporary `transcript-<pid>-<id>.json` files for active sessions, removed automatically on `/new` or exit.
- **`~/.gemini/config/agents/vela-shell.md`**: static minimal `run_command`-only agent profile written when using `google_oauth` (`agy`).

</details>

## Development

See [how Vela works](DESIGN.md). Run `python -m unittest discover -s tests -v` to run the offline unit test suite (`python vela.py --commands` lists commands offline).

To build and verify the same clean release folder that GitHub Actions packages, run `python package_vela.py dist/Vela`, then `python -B dist/Vela/vela.py --commands`. Choose a new output folder for each build; the package excludes local `.env`, state, and saved session files.

---

*Vela* is Latin for “sails” and the name of a constellation in the southern sky.
