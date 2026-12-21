# Vela design

Vela runs independently of any project. The current working directory belongs to the session. Provider settings belong to the launcher installation or the file selected with --env.

- vela.py owns the terminal, chat state, model choice, Freehand prompt (`build_freehand_prompt`), runtime meter (`format_runtime_meter`), `transcript.json` lifecycle, and streaming.
- vela_terminal.py draws the interactive banner, account bar and command menu. Redirected sessions use the plain prompt.
- vela_commands.py keeps command help and input rules together. Local commands never fall through to the chat stream. `/plan` and `/review` prepend advisory prompt instructions without restricting tools.
- providers.py handles model discovery, authentication, streaming, the cross-platform `bash` tool loop (`timeout_seconds`), live transcript reload (`load_valid_transcript`), and stripped-down YOLO OAuth wrappers (`danger-full-access` for Codex, `--dangerously-skip-permissions` with the minimal `vela-freehand` agent for Antigravity). The CLI sends a fully qualified model ID so provider selection stays stable.
- vela.bat is the Windows entry point. It works from another project without changing directories.
- package_vela.py selects the files for both local installs and the GitHub download. Make changes in the repository, then test a fresh build. Keep settings, saved conversations, runtime transcripts, and provider credentials outside the package.

Vela follows the Freehand + Pi always-YOLO design: every provider gets direct shell execution in the session workspace with no `/mode`, `--mode`, or `/persist` harness gates. Active sessions lazily write their conversation transcript to `~/.vela-cli/runtime/transcript-<pid>-<id>.json` (never inside the user's project). Models may edit that JSON file to prune or summarize their own context; Vela validates and reloads valid non-empty user/assistant arrays between tool rounds and turns, ignores corrupt edits, syncs on `/undo`, `/trim`, and `/resume`, and deletes the file on `/new` or session close.

On turn 2 and later, Vela feeds a compact runtime meter (turn number, context size, last token breakdown, session tokens/cost, and elapsed time) into the model context—appended to `system_prompt` for non-Codex models and prepended to the user input for warm Codex threads so `baseInstructions` stays stable and reuses the thread.

When a model or folder changes, discard the old chat, delete its runtime transcript, and close the previous Codex session. When history changes, reset the Codex thread so the next prompt uses the edited conversation. Snapshot files contain only the model ID, workspace path and message pairs.
