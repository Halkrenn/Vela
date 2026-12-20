# Vela design

Vela runs independently of any project. The current working directory belongs to the session. Provider settings belong to the launcher installation or the file selected with --env.

- vela.py owns the terminal, chat state, model choice and streaming.
- vela_commands.py keeps command help and input rules together. Local commands never fall through to the chat stream. Planning and review select read-only mode for a single request.
- providers.py handles model discovery, authentication, streaming and provider tools. The CLI sends a fully qualified model ID so provider selection stays stable.
- vela.bat is the Windows entry point. It works from another project without changing directories.

When a model or folder changes, discard the old chat and close the previous Codex session. When history changes, reset the provider thread so the next prompt uses the edited conversation. Snapshot files contain only the model ID, workspace path and message pairs. They never restore permissions or execution state.
