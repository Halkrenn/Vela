![Vela](assets/vela.svg)

[![Build and tests](https://github.com/Halkrenn/Vela/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/Halkrenn/Vela/actions/workflows/build.yml)
[![Python 3.10 or newer](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![Release downloads](https://img.shields.io/github/downloads/Halkrenn/Vela/total?label=release%20downloads)](https://github.com/Halkrenn/Vela/releases)
[![GitHub stars](https://img.shields.io/github/stars/Halkrenn/Vela?style=flat)](https://github.com/Halkrenn/Vela/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/Halkrenn/Vela)](https://github.com/Halkrenn/Vela/commits/main/)

Vela is a minimalist, zero-dependency CLI harness for model intelligence—molded after Microsoft Research's **Freehand** and **Pi**. Connect your subscription or API key, pick a model, and work directly with `bash` out of the box—no setup slash commands, bloated tool suites, or approval popups.

*The model is the wind. Vela is the sail that catches it.*

## Quick start

**Python 3.10+** · Zero third-party Python packages

~~~sh
git clone https://github.com/Halkrenn/Vela.git
cd Vela
python vela.py
~~~

Or download the latest **Vela-v0.2.0.zip** from [Releases](https://github.com/Halkrenn/Vela/releases) and extract it. On Windows, double-click `vela.bat` or run `python vela.py` (`--cwd <folder>`, `--model <provider:slug>`, `--env <path>`, `--commands`).

1. Run `/login` to connect OpenRouter, ChatGPT, or Google Gemini—or [set an API key](#providers).
2. Run `/models` and pick a model by number.
3. Type what you want built, debugged, or explored.

Type `/` to open the command menu. Keep typing to filter it, use ↑ and ↓ to move, and press Enter to choose. Tab fills in a command so you can add arguments. Esc closes the menu. Press Page Up or Page Down to scroll through the conversation.

The bottom bar shows the active account's quota or OpenRouter balance (refreshed in the background every ~90 seconds; run `/usage` to check reported session tokens, cost, and quota).

## How the harness works

Vela stays out of the model's way and exposes four primitives across every session:

1. **~130-word non-prescriptive runtime prompt:** States only the workspace path, OS platform, `bash` tool signature, and live transcript path (*"Nothing else is decided for you"*).
2. **Single `bash(command, timeout_seconds)` tool:** Models run shell commands directly in the workspace and choose their own per-command `timeout_seconds` (`1`–`86400`, default `120`, up to `64` tool rounds per turn). Output is bounded to 30,000 characters (preserving head + tail), and timed-out or interrupted (`Ctrl+C`) commands clean up their full process tree. On Windows, Vela probes `bash` (including Git Bash) and falls back automatically to `powershell.exe -NoProfile -Command`.
3. **Editable memory (`transcript.json`):** Active chats write their live `user`/`assistant` message list atomically to `~/.vela-cli/runtime/transcript-<pid>-<id>.json` (never inside your project). The model can inspect, summarize, or prune that file via `bash` to manage its own context window; Vela validates and reloads edits between rounds and turns while ignoring malformed writes.
4. **Model-visible runtime meter & early-stop diagnostics:** From turn 2 onward, Vela feeds a one-line `[runtime: turn=... | context_chars=... | last=... tok (in / out) | session=... | elapsed=...]` readout back to the model and prints the `(X in / Y out)` token breakdown in the terminal. Truncated, filtered, or reasoning-only empty replies print explicit `[warning]` diagnostics with the provider's `finish_reason` or `stderr`.

> [!WARNING]
> **Use trusted workspaces.** Vela runs always-YOLO by default with no confirmation prompts. Models can inspect, edit, and execute commands directly in the current workspace folder.

## Providers

Every provider runs in always-YOLO mode with shell execution in the session folder:

- **Direct HTTP APIs (`openrouter`, `openai_api`, `gemini_api`, `anthropic_api`):** Raw SSE streaming directly against the model endpoint with only Vela's minimal prompt and the single `bash` tool.
- **ChatGPT OAuth (`chatgpt_oauth` via Codex CLI):** Drives `codex app-server` with `baseInstructions` (replacing Codex's default prompt), `sandbox: "danger-full-access"`, `approvalPolicy: "never"`, and empty `mcp_servers`.
- **Google OAuth (`google_oauth` via Antigravity `agy` CLI):** Launches `agy` with `--dangerously-skip-permissions`, `--disable-slash-commands`, and a minimal `~/.gemini/config/agents/vela-freehand.md` profile restricted to `run_command`.

<details>
<summary>Connection options, API keys, and model prefixes</summary>

| Connection | Setup | Model prefix |
| --- | --- | --- |
| OpenRouter | `/login` (browser PKCE or key paste) or `OPENROUTER_API_KEY` | `openrouter:` |
| ChatGPT | Codex CLI and `/login` | `chatgpt_oauth:` |
| Google | Antigravity CLI (`agy`) and `/login` | `google_oauth:` |
| OpenAI | `OPENAI_API_KEY` | `openai_api:` |
| Gemini | `GEMINI_API_KEY` | `gemini_api:` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic_api:` |

Set keys in your environment or a local `.env` beside `vela.py`. Keep them out of chat and Git. Use `/model provider:slug` to select a model directly. Bare names default to OpenRouter.

</details>

## Everyday commands

| Task | Commands |
| --- | --- |
| Accounts and models | `/login [provider]` · `/logout [provider]` · `/models [filter]` · `/model [provider:slug]` |
| Model shortcuts | `/favorite <name>` · `/favorites` · `/use <name>` |
| Workspace | `/cwd [folder]` · `/status` · `/doctor` |
| Local Git changes | `/diff` · `/diff staged` *(local only—never sent to a model)* |
| Advisory prompts | `/plan <task>` · `/review <focus>` *(prepends do-not-edit guidance while keeping `bash` inspection)* |
| Multiline input | `/paste`, then `/send` or `/cancel` |
| Usage and history | `/context` · `/usage` · `/history [count]` |
| Chat controls | `/retry` · `/undo` · `/trim <count>` · `/new` |
| Snapshots & export | `/save <name>` · `/sessions` · `/resume <name>` · `/export <name>` |
| Help & exit | `/` · `/help [search]` · `/exit` |

**Save before switching models or folders.** Either change starts a fresh chat. Press **Ctrl+C** to interrupt an active turn and terminate any running command. `/retry` resends the last user prompt (which may repeat tool actions and incur charges); `/undo` removes the last exchange from chat without reverting disk edits.

<details>
<summary>Where Vela stores your data</summary>

- **`.vela_state.json`** (beside `vela.py`): remembers the last selected model.
- **`.env`** (beside `vela.py`, optional): stores configured API keys locally.
- **`~/.vela-cli/sessions/`**, **`exports/`**, **`favorites/`**: saved JSON chat snapshots (including model-pruned transcripts), Markdown exports, and model bookmarks.
- **`~/.vela-cli/runtime/`**: temporary `transcript-<pid>-<id>.json` files for active sessions, removed automatically on `/new` or exit.
- **`~/.gemini/config/agents/vela-freehand.md`**: static minimal `run_command`-only agent profile written when using `google_oauth` (`agy`).

</details>

## Development

See [how Vela works](DESIGN.md). Run `python -m unittest discover -q` to run the offline unit test suite (`python vela.py --commands` lists commands offline).

To build and verify the same clean release folder that GitHub Actions packages, run `python package_vela.py dist/Vela`, then `python -B dist/Vela/vela.py --commands`. Choose a new output folder for each build; the package excludes local `.env`, state, and saved session files.

---

*Vela* is Latin for “sails” and the name of a constellation in the southern sky.
