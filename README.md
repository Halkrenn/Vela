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

Type `/` for all commands or `/help model` to search. To browse commands offline, run `python vela.py --commands`.

## Everyday commands

| Task | Commands |
| --- | --- |
| Model shortcuts | `/favorite fast` · `/use fast` |
| Workspace | `/status` · `/doctor` · `/cwd` |
| Local Git changes | `/diff` · `/diff staged` |
| Planning and review | `/plan <task>` · `/review <focus>` |
| Keep working on a task | `/persist <task>` · `/persist on` · `/persist off` · `/persist status` |
| Multiline prompts | `/paste`, then `/send` or `/cancel` |
| Usage and history | `/context` · `/history 5` · `/usage` |
| Chat controls | `/undo` · `/trim 3` · `/new` |
| Saved chats | `/save draft` · `/sessions` · `/resume draft` |
| Markdown export | `/export notes` |

**Save before switching models or folders.** Either change starts a fresh chat. To resume a saved chat, select its original model and folder first.

## Task persistence

```text
/persist Find the failing parser test, fix the cause, and rerun the suite.
```

Vela asks the selected model to work through the task and explain how it checked the result. If the model reports progress and explicitly asks for another step, Vela continues in the same folder and permission mode. Choose `/mode edit` first if you want a tool-enabled model to change files.

Each task can use **up to six model calls**, including the first. Each call can incur charges. Press **Ctrl+C** to interrupt. Vela stops on a reported completion or blocker, a missing or repeated progress report, or a provider error. The model reports verification. Vela does not independently certify the result.

Use `/persist on` for regular prompts and multiline messages in this chat. Check with `/persist status` or disable with `/persist off`. Starting a new chat, resuming a snapshot, or switching models or folders resets it. Planning, review and retry commands stay single-turn.

## Providers

**Codex and Antigravity** can inspect files and run commands. For text-only connections, paste the code you want reviewed. `/diff` never sends changes to a model.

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

## Permissions and privacy

Vela starts in read-only mode. `/mode edit` requests write access and `/mode ro` switches back. Both `/plan` and `/review` request read-only access for one prompt.

> [!WARNING]
> **Use trusted workspaces.** Vela relies on the provider to enforce permissions. Codex runs without approval prompts and has network access in edit mode. Antigravity skips permission prompts even in plan mode.

Press **Ctrl+C** to interrupt a reply. `/retry` can repeat tool actions and incur charges. `/undo` removes a chat exchange and leaves files unchanged.

<details>
<summary>Where Vela stores your data</summary>

Vela keeps chat in memory until you save or export it. Providers may retain their own history. Local files are plain text.

The last model selection lives in `.vela_state.json` beside `vela.py`. Under `~/.vela-cli/`, Vela stores chats in `sessions/`, Markdown files in `exports/`, and model shortcuts in `favorites/`.

Resuming a chat keeps your current permissions.

</details>

## Development

See [how Vela works](DESIGN.md). Run `python -m unittest discover -q` to test locally with simulated providers.

---

*Vela* is Latin for “sails” and the name of a constellation in the southern sky.
