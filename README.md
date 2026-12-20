# Vela

A lightweight harness for model intelligence.

> The model is the wind. Vela is the sail that catches it.

Vela takes its name from the Latin word for sails and the constellation of the same name. It gives you one terminal for working with different AI models across projects.

## Get started

Vela uses Python 3.10 or newer and the Python standard library.

~~~sh
git clone https://github.com/Halkrenn/Vela.git
cd Vela
python vela.py --commands
python vela.py
~~~

On Windows, double-click `vela.bat` or run it by path from any project folder. It keeps the folder you launched it from. Use `--cwd "path to project"` to start elsewhere. The launcher uses Python when available and falls back to uv.

The `--commands` option works offline. Normal startup checks provider status. Type `/` to browse commands, `/help model` to search, or `//` to start a message with a literal slash.

## Choose a model

Use `/login` for ChatGPT through Codex, Google through Antigravity, or OpenRouter. For direct API access, set the appropriate variable in your environment or in a local `.env` beside `vela.py`. Keep credentials out of chat and Git.

| Connection | Model prefix | Setup | Workspace tools |
| --- | --- | --- | --- |
| ChatGPT | `chatgpt_oauth:` | Codex CLI | Yes |
| Google | `google_oauth:` | Antigravity CLI (`agy`) | Yes |
| OpenRouter | `openrouter:` | Browser login or `OPENROUTER_API_KEY` | Text only |
| OpenAI | `openai_api:` | `OPENAI_API_KEY` | Text only |
| Gemini | `gemini_api:` | `GEMINI_API_KEY` | Text only |
| Anthropic | `anthropic_api:` | `ANTHROPIC_API_KEY` | Text only |

Browse with `/models` or enter `/model provider:slug`. Bare model names go to OpenRouter. Vela remembers the selection in `.vela_state.json`. Text-only connections receive conversation text. Paste relevant excerpts if you want those models to review code.

## Try a session

~~~text
/models
/favorite fast
/plan How should we test the import feature?
/save import-plan
/diff staged
/review Check the staged changes for missing tests
/export review-notes
~~~

| Goal | Commands |
| --- | --- |
| Switch models | `/favorites`, `/use fast`, `/models filter` |
| Check the workspace | `/cwd`, `/mode`, `/status`, `/doctor` |
| See recent work | `/context`, `/history 5`, `/usage` |
| Edit chat history | `/undo`, `/trim 3`, `/new` |
| Resume a saved chat | `/sessions`, `/resume import-plan` |
| Compose a multiline message | `/paste`, then `/send` or `/cancel` on its own line |

`/diff` shows tracked Git changes locally. It does not send them to a model. Unknown commands also stay local. Ctrl+C interrupts an active reply. `/retry` resends a prompt and can repeat tool actions or incur usage.

## Permissions and privacy

Vela starts in read-only mode. `/mode edit` requests workspace writes and `/mode ro` switches back. `/plan` and `/review` request read-only access for a single prompt.

**Use trusted workspaces.** The provider tools enforce permissions. The Codex adapter suppresses approval requests and enables network access in edit mode. The Antigravity adapter skips permission prompts even in plan mode. Vela does not independently enforce those restrictions.

Changing models or folders starts a fresh chat. Save first if you want to return to it. Vela keeps messages in memory until you save or export. Providers may retain their own history.

Local files under `~/.vela-cli` are plain text. Snapshots in `sessions` require the original model and folder. Resuming replaces the current conversation and keeps your current permission mode. Markdown copies go in `exports` and model shortcuts in `favorites`. Use unique names with letters, digits, underscores and hyphens.

## Development

Run `python -m unittest discover -q` in the repository. Tests use temporary files, simulated providers and a local browser callback. See [DESIGN.md](DESIGN.md) for the code structure.
