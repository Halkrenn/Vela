![Vela](assets/vela.svg)

[![Build and tests](https://github.com/Halkrenn/Vela/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/Halkrenn/Vela/actions/workflows/build.yml)
[![Python 3.10 or newer](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![Release downloads](https://img.shields.io/github/downloads/Halkrenn/Vela/total?label=release%20downloads)](https://github.com/Halkrenn/Vela/releases)
[![GitHub stars](https://img.shields.io/github/stars/Halkrenn/Vela?style=flat)](https://github.com/Halkrenn/Vela/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/Halkrenn/Vela)](https://github.com/Halkrenn/Vela/commits/main/)

Vela is a lightweight command-line harness for AI models. Use one terminal to switch providers, plan changes, and review code across projects.

*The model is the wind. Vela is the sail that catches it.*

## Quick start

**Python 3.10+** · No extra Python packages required

~~~sh
git clone https://github.com/Halkrenn/Vela.git
cd Vela
python vela.py
~~~

On Windows, you can also double-click `vela.bat`. Use `/cwd <folder>` to open a project.

1. Run `/login` to connect an account, or [set an API key](#providers).
2. Run `/models` and pick a model by number.
3. Ask a question, or try `/plan How should I test a CSV importer?`

Type `/` to open the command menu. Keep typing to filter it, use ↑ and ↓ to move, and press Enter to choose. Tab fills in a command so you can add arguments. Esc closes the menu. Press Page Up or Page Down to scroll through the conversation.

The bottom bar shows the selected account’s reported limits or OpenRouter balance. Vela checks that provider in the background about every 90 seconds while waiting for input. Use `/usage` to request a refresh. If the provider doesn't report a balance or limit, Vela shows “usage unavailable.”

For full help, enter `/` on its own or use `/help model` to search. To browse commands offline, run `python vela.py --commands`.

## Everyday commands

| Task | Commands |
| --- | --- |
| Model shortcuts | `/favorite fast` · `/use fast` |
| Workspace | `/status` · `/doctor` · `/cwd` |
| Local Git changes | `/diff` · `/diff staged` |
| Planning and review | `/plan <task>` · `/review <focus>` |
| Multiline prompts | `/paste`, then `/send` or `/cancel` |
| Usage and history | `/context` · `/history 5` · `/usage` |
| Chat controls | `/undo` · `/trim 3` · `/new` |
| Saved chats | `/save draft` · `/sessions` · `/resume draft` |
| Markdown export | `/export notes` |

**Save before switching models or folders.** Either change starts a fresh chat. To resume a saved chat, select its original model and folder first.

## Freehand always-YOLO harness

Vela gives the active model a minimal Freehand + Pi environment with direct shell access in the session workspace:

- **API providers** (OpenRouter, OpenAI, Gemini, Anthropic) run a streaming multi-round `bash` tool loop with caller-chosen `timeout_seconds` (`1`–`86400`, default `120`).
- **ChatGPT OAuth (Codex)** runs `codex app-server` with `danger-full-access`, `approvalPolicy: "never"`, and minimal `baseInstructions`.
- **Google OAuth (Antigravity / `agy`)** runs with `--dangerously-skip-permissions` and the minimal `vela-freehand` shell-only agent.

`/plan <task>` and `/review <focus>` prepend advisory instructions asking the model not to modify files; they do not restrict tool capabilities. `/diff` stays strictly local and never sends changes to a model.

> [!WARNING]
> **Use trusted workspaces.** Vela runs always-YOLO with no `/mode` or confirmation gates. Models can inspect, modify, and execute commands directly in the session folder.

During an active chat, Vela keeps a live transcript file at `~/.vela-cli/runtime/transcript-<pid>-<id>.json` (never inside your project). The model may read, trim, or rewrite it to manage its own context; Vela ignores invalid edits and deletes the file on `/new` or exit. After turn 1, Vela also reports a compact runtime meter (`turn`, `context_chars`, `last` token `in / out` breakdown, session tokens/cost, and elapsed time) to the model and prints the same `(X in / Y out)` breakdown in the terminal.

Press **Ctrl+C** to interrupt a reply. `/retry` can repeat tool actions and incur charges. `/undo` removes a chat exchange and leaves files unchanged.

## Providers

<details>
<summary>Connection options, API keys, and model prefixes</summary>

| Connection | Setup | Model prefix |
| --- | --- | --- |
| ChatGPT | Codex CLI and `/login` | `chatgpt_oauth:` |
| Google | Antigravity CLI (`agy`) and `/login` | `google_oauth:` |
| OpenRouter | `/login` or `OPENROUTER_API_KEY` | `openrouter:` |
| OpenAI | `OPENAI_API_KEY` | `openai_api:` |
| Gemini | `GEMINI_API_KEY` | `gemini_api:` |
| Anthropic | `ANTHROPIC_API_KEY` | `anthropic_api:` |

Set keys in your environment or a local `.env` beside `vela.py`. Keep them out of chat and Git. Use `/model provider:slug` to select a model directly. Bare names go to OpenRouter.

</details>

<details>
<summary>Where Vela stores your data</summary>

Vela keeps chat in memory until you save or export it. Active turns temporarily write `~/.vela-cli/runtime/transcript-<pid>-<id>.json` and delete it on `/new` or exit. Providers may retain their own history. Local files are plain text.

The last model selection lives in `.vela_state.json` beside `vela.py`. Under `~/.vela-cli/`, Vela stores chats in `sessions/`, Markdown files in `exports/`, model shortcuts in `favorites/`, and temporary live transcripts in `runtime/`.

</details>

## Development

See [how Vela works](DESIGN.md). Run `python -m unittest discover -q` to test locally with simulated providers.

To try the same files that GitHub packages, run `python package_vela.py dist/Vela`, then `python dist/Vela/vela.py --commands`. Choose a new output folder for each build. The package excludes local settings and credentials.

---

*Vela* is Latin for “sails” and the name of a constellation in the southern sky.
