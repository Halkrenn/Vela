# Vela Freehand + Pi Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn Vela into an always-YOLO, zero-dependency Freehand + Pi harness with a ~200-word non-prescriptive runtime prompt, a single `bash(command, timeout_seconds)` tool loop, editable `transcript.json` memory, a model-visible runtime meter, and stripped-down YOLO OAuth overrides for Codex and Antigravity.

**Architecture:** `providers.py` gains a cross-platform `bash` runner, multi-round SSE tool-calling across OpenRouter/OpenAI/Anthropic/Gemini with live `transcript.json` reload and input/output token aggregation, plus stripped-down YOLO configs for `codex app-server` (`baseInstructions`, `danger-full-access`) and `agy` (`--agent vela-freehand` with `run_command` only, `--dangerously-skip-permissions`). `vela.py`, `vela_commands.py`, and `vela_terminal.py` drop mode-switching (`/mode`, `--mode`) and prescriptive `/persist` markers, manage the per-session `transcript.json` under `data_dir/runtime/`, and feed the per-turn runtime meter back to the model and terminal.

**Tech Stack:** Python 3.10+ standard library (`subprocess`, `urllib.request`, `json`, `threading`, `unittest`).

**Spec:** `docs/superpowers/specs/2026-12-20-yolo-bash-harness-design.md`

## Global Constraints

- Python 3.10+ standard library only—no third-party packages.
- Must pass `python -m unittest discover -q` and `python vela.py --commands` on both Windows and Linux, and keep `package_vela.py` clean-package file list intact (`vela.py`, `vela_commands.py`, `vela_terminal.py`, `providers.py`, `vela.bat`, `README.md`, `DESIGN.md`, `assets/vela.svg`).
- Store `transcript.json` under `self.data_dir / "runtime"`, never inside the user's project workspace.
- Resolve `bash` via `PATH` or standard Windows Git Bash paths, falling back to `powershell.exe -NoProfile -Command` on Windows or `/bin/sh -c` on POSIX when `bash` is absent.
- Never scrape internal `codex`/`agy` OAuth credentials; use documented CLI flags (`codex` `baseInstructions` + `danger-full-access`; `agy --agent vela-freehand --dangerously-skip-permissions`).

## Review Focus

1. **Malformed or non-object streaming tool arguments JSON:** Invalid JSON in `function.arguments` / `partial_json` returns a `[tool_error: invalid JSON arguments ...]` tool output to the model instead of crashing `_stream_sse_api` (tested in Task 2).
2. **Corrupted or invalid `transcript.json` written by a bash command:** Invalid JSON, non-list root, empty list, or items missing string `role`/`content` are ignored safely so the active turn continues with in-memory history (tested in Task 2).
3. **Out-of-range/non-numeric `timeout_seconds` or hanging command:** `timeout_seconds` values like `"abc"`, `0`, `-10`, or `9999999` clamp safely into `[1, 86400]` (default `120`), and timed-out subprocesses are killed and return `[timed out after Ns]` without aborting the turn (tested in Task 1).
4. **Multi-megabyte command output from `bash`:** Output exceeding `BASH_MAX_OUTPUT_CHARS` (`30000`) preserves head and tail with `[... truncated N chars ...]` plus `[exit_code: N]` so follow-up HTTP payloads stay bounded (tested in Task 1).
5. **Gemini thinking models requiring `thoughtSignature` on echoed `functionCall` parts:** `_stream_sse_api` preserves raw model `part` dictionaries (including `thoughtSignature`) when appending model tool-call turns for `gemini_api` (tested in Task 2).

---

## File Structure

- Modify: `providers.py` — `find_bash_bin`, `_clamp_bash_timeout`, `_run_bash_tool`, `load_valid_transcript`, multi-round `bash` tool loop in `_stream_sse_api`, `input_tokens`/`output_tokens` aggregation, `CodexAppServerSession` always-YOLO `baseInstructions` + `mcp_servers: {}`, `_ensure_agy_freehand_agent` + YOLO `_stream_google_oauth` with 500-char `stderr_tail`.
- Modify: `vela.py` — `build_freehand_prompt`, `format_runtime_meter`, per-session `transcript.json` under `data_dir / "runtime"`, always-YOLO `VelaSession` (removing `sandbox`, `--mode`, `TASK_PROMPT`, `PERSIST_LIMIT`, and Codex `confirm` prompts), `(X in / Y out)` turn meter display.
- Modify: `vela_commands.py` — remove `/mode`, `permissions` alias, and `/persist`; sync `transcript.json` on `/new`, `/undo`, `/trim`, `/resume`; update `/context`.
- Modify: `vela_terminal.py` — remove `sandbox` and `persist_enabled` from footer display.
- Modify: `DESIGN.md`, `README.md` — document Freehand + Pi always-YOLO `bash` architecture.
- Create: `test_freehand.py` — unit tests for `bash` runner, multi-round SSE tool loops, `transcript.json` live reload, stripped-down OAuth flags, Freehand prompt, and runtime meter.
- Modify: `test_commands.py`, `test_package.py`, `test_permissions.py`, `test_providers.py`, `test_terminal.py`, `test_vela.py`, `test_vela_truncation.py` — update legacy `sandbox`/`/mode`/`/persist` expectations to always-YOLO contracts.

---

### Task 1: Cross-Platform `bash` Tool Runner in `providers.py`

**Files:**
- Modify: `providers.py`
- Create: `test_freehand.py`

**Interfaces:**
- Produces:
  - `BASH_MAX_OUTPUT_CHARS = 30_000`
  - `BASH_TOOL_DESCRIPTION = "Execute a bash command in the workspace directory."`
  - `find_bash_bin() -> str | None`
  - `_clamp_bash_timeout(raw: Any, default: int = 120) -> int` (clamps to `[1, 86400]`)
  - `_run_bash_tool(command: str, cwd: Path, timeout_seconds: Any = 120, on_event: Callable[[dict[str, Any]], None] | None = None) -> str`

- [ ] **Step 1: Write failing tests in `test_freehand.py` (`BashToolExecutionTests`)**

```python
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import providers


class BashToolExecutionTests(unittest.TestCase):
    def test_clamp_bash_timeout_handles_invalid_and_extreme_values(self) -> None:
        self.assertEqual(providers._clamp_bash_timeout(None), 120)
        self.assertEqual(providers._clamp_bash_timeout("abc"), 120)
        self.assertEqual(providers._clamp_bash_timeout(0), 1)
        self.assertEqual(providers._clamp_bash_timeout(-50), 1)
        self.assertEqual(providers._clamp_bash_timeout(9999999), 86400)
        self.assertEqual(providers._clamp_bash_timeout("45"), 45)

    def test_run_bash_tool_executes_in_cwd_emits_event_and_reports_exit_code(self) -> None:
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hello.txt").write_text("vela-freehand", encoding="utf-8")
            out = providers._run_bash_tool("cat hello.txt || type hello.txt", root, timeout_seconds=10, on_event=events.append)
        self.assertIn("vela-freehand", out)
        self.assertIn("[exit_code: 0]", out)
        self.assertEqual(events, [{"type": "tool_start", "command": "cat hello.txt || type hello.txt"}])

    def test_run_bash_tool_handles_timeout_without_raising(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.communicate.side_effect = [providers.subprocess.TimeoutExpired(cmd="sleep", timeout=2), ("", "")]
            out = providers._run_bash_tool("sleep 10", Path(tmp), timeout_seconds=2)
            proc.kill.assert_called_once()
        self.assertIn("[timed out after 2s]", out)

    def test_run_bash_tool_truncates_large_output_preserving_head_and_tail(self) -> None:
        big = "HEAD_MARKER_" + ("x" * 40_000) + "_TAIL_MARKER"
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch("providers.subprocess.Popen") as m_popen:
            proc = m_popen.return_value
            proc.communicate.return_value = (big, "")
            proc.returncode = 0
            out = providers._run_bash_tool("big", Path(tmp))
        self.assertIn("HEAD_MARKER_", out)
        self.assertIn("_TAIL_MARKER", out)
        self.assertIn("truncated", out)
        self.assertLessEqual(len(out), providers.BASH_MAX_OUTPUT_CHARS + 200)
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest test_freehand -v`
Expected: FAIL (`AttributeError: module 'providers' has no attribute '_clamp_bash_timeout'`).

- [ ] **Step 3: Implement `find_bash_bin`, `_clamp_bash_timeout`, and `_run_bash_tool` in `providers.py`**

- `find_bash_bin()` checks `_find_cli_bin("bash", [Path("C:/Program Files/Git/bin/bash.exe"), Path("C:/Program Files (x86)/Git/bin/bash.exe"), Path.home() / "AppData/Local/Programs/Git/bin/bash.exe"])`.
- `_run_bash_tool` emits `{"type": "tool_start", "command": command.strip()}`, launches `[bash_bin, "-lc", command]` (or `["powershell.exe", "-NoProfile", "-Command", command]` on `os.name == "nt"` when `bash_bin` is `None`, else `["/bin/sh", "-c", command]`) via `subprocess.Popen` (`stdout=PIPE`, `stderr=STDOUT`, `stdin=DEVNULL`, `text=True`, `encoding="utf-8"`, `errors="replace"`, `cwd=str(cwd)`, `creationflags=NO_WINDOW`), kills on `TimeoutExpired`, truncates middle when `len(output) > BASH_MAX_OUTPUT_CHARS` (`15_000` head + `15_000` tail), and appends `\n[exit_code: {rc}]`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest test_freehand -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add providers.py test_freehand.py
git commit -m "Add cross-platform bash tool runner with dynamic timeouts"
```

---

### Task 2: Editable `transcript.json` Reload & Multi-Round SSE `bash` Loop in `providers.py`

**Files:**
- Modify: `providers.py`
- Modify: `test_freehand.py`

**Interfaces:**
- Consumes: `_run_bash_tool`, `_clamp_bash_timeout` from Task 1.
- Produces:
  - `MAX_TOOL_ROUNDS = 64`
  - `load_valid_transcript(path: Path | None) -> list[dict[str, str]] | None` (returns validated non-empty list of `{"role": "user"|"assistant", "content": str}`, or `None` if missing/invalid)
  - `_stream_sse_api(..., cwd: Path | None = None, transcript_path: Path | None = None) -> dict[str, Any]` returning `reply`, `tokens`, `input_tokens`, `output_tokens`, `usd`, `finish_reason`, `warning`, and `transcript_messages` (`list[dict[str, str]] | None` when `transcript_path` was modified on disk during the turn).
  - `stream_model_messages(..., transcript_path: Path | None = None) -> dict[str, Any]` propagating `input_tokens`, `output_tokens`, and `transcript_messages`.

- [ ] **Step 1: Write failing tests in `test_freehand.py` (`SseBashLoopTests` and `TranscriptReloadTests`)**

Add tests asserting:
1. `test_load_valid_transcript_rejects_corrupt_or_empty_files`: invalid JSON, `{}`, `[]`, and `[{"role": "system", "content": "x"}]` return `None`; valid `[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]` returns normalized list.
2. `test_openrouter_multi_round_bash_loop_and_malformed_args_recovery`: Round 1 streams fragmented `delta.tool_calls` with invalid JSON `"{bad"` -> `_stream_sse_api` does not crash, sends `role: "tool"` error result; Round 2 streams valid `{"command": "echo ok", "timeout_seconds": 9}` -> executes `_run_bash_tool` with `timeout_seconds=9`; Round 3 streams `"Done"` with `usage: {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125}` -> returns `reply == "Done"`, `input_tokens >= 100`, `output_tokens >= 25`.
3. `test_anthropic_multi_round_bash_loop`: Round 1 emits `content_block_start` (`tool_use`, `id="tu_1"`, `name="bash"`), `input_json_delta` (`partial_json='{"command":"pwd"}'`), `message_delta` (`stop_reason="tool_use"`); Round 2 receives assistant `tool_use` + user `tool_result` in payload and emits `text_delta` `"Finished"`.
4. `test_gemini_multi_round_bash_loop_preserves_thought_signature`: Round 1 emits `candidates[0].content.parts = [{"functionCall": {"name": "bash", "args": {"command": "ls"}}, "thoughtSignature": "sig-abc"}]`; Round 2 request payload preserves `"thoughtSignature": "sig-abc"` on the echoed model part and appends `user` `functionResponse`, returning `"Gem done"`, `input_tokens` (`promptTokenCount`), and `output_tokens` (`candidatesTokenCount`).
5. `test_sse_loop_reloads_edited_transcript_mid_turn`: `transcript_path` starts with 3 turns; mocked `_run_bash_tool` rewrites `transcript_path` down to 1 pruned summary turn; Round 2's outbound HTTP payload uses the pruned history + active tool exchange and returns `res["transcript_messages"]` matching the pruned file, while corrupting `transcript_path` to `"not-json"` leaves history uncorrupted.

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest test_freehand -v`
Expected: FAIL (`AttributeError: module 'providers' has no attribute 'load_valid_transcript'`).

- [ ] **Step 3: Implement `load_valid_transcript` and multi-round `_stream_sse_api` tool loop in `providers.py`**

- Define `BASH_JSON_SCHEMA = {"type": "object", "properties": {"command": {"type": "string", "description": "Shell command to run."}, "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (1-86400, default 120)."}}, "required": ["command"]}`.
- In `_stream_sse_api`:
  - Track `initial_raw_transcript = transcript_path.read_text(...)` if `transcript_path and transcript_path.exists()`.
  - After executing tool calls in a round, if `transcript_path` exists and its text changed, call `load_valid_transcript(transcript_path)`; if valid, replace the base conversation prefix with the reloaded messages (keeping the current turn's active tool-call/tool-result suffix) and store `reloaded_transcript`.
  - Parse tool argument JSON with `try: args = json.loads(raw_args or "{}")`; if `JSONDecodeError` or `not isinstance(args, dict)`, set tool output to `"[tool_error: invalid JSON arguments]"` instead of executing `_run_bash_tool`.
  - Accumulate `total_tokens`, `input_tokens`, `output_tokens`, and `usd` across rounds (`prompt_tokens`/`completion_tokens` on OpenRouter/OpenAI; `promptTokenCount`/`candidatesTokenCount` on Gemini; `input_tokens`/`output_tokens` on Anthropic) and include them in `usage` events and return dict.
- Propagate `cwd` and `transcript_path` from `stream_model_messages` into `_stream_sse_api`, and include `input_tokens`, `output_tokens`, and `transcript_messages` in `stream_model_messages` return dict.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest test_freehand test_providers test_vela_truncation -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add providers.py test_freehand.py
git commit -m "Add multi-round SSE bash tool loop and live transcript reload"
```

---

### Task 3: Stripped-Down Always-YOLO OAuth (`codex` & `agy`) in `providers.py`

**Files:**
- Modify: `providers.py`
- Modify: `test_freehand.py`
- Modify: `test_permissions.py`
- Modify: `test_providers.py`

**Interfaces:**
- Produces:
  - `_ensure_agy_freehand_agent(system_prompt: str, agents_dir: Path | None = None) -> str | None` (writes `vela-freehand.md` with `tools: [run_command]` and `system_prompt`, returning `"vela-freehand"` or `None` on `OSError`)
  - `CodexAppServerSession(cwd: Path | str | None = None, timeout_s: float = 600.0)` using `sandbox="danger-full-access"`, `approvalPolicy="never"`, `baseInstructions`, and `config={"mcp_servers": {}}` (accepts and ignores legacy `sandbox` kwarg if passed so callers stay clean during transition).
  - `_stream_google_oauth(slug: str, prompt: str, cwd: Path, *, system_prompt: str = "", agents_dir: Path | None = None, on_event: Callable[[dict[str, Any]], None] | None = None, timeout_s: float = 600.0) -> dict[str, Any]` launching `agy --disable-slash-commands --dangerously-skip-permissions [--agent vela-freehand] --output-format stream-json --model <slug> -p <prompt>`, keeping `stderr_tail` up to `500` chars, and extracting `input_tokens` / `output_tokens` from `result.usage`.

- [ ] **Step 1: Write failing tests in `test_freehand.py` (`OAuthYoloTests`) and update `test_permissions.py`**

Add tests asserting:
1. `_ensure_agy_freehand_agent` writes `vela-freehand.md` with `name: vela-freehand` and `tools:\n  - run_command`, and `_stream_google_oauth` passes `--dangerously-skip-permissions` + `--agent vela-freehand` (without `--sandbox` or `--mode plan`), omits `system_prompt` duplication from `-p` when `--agent` succeeds, falls back cleanly when `_ensure_agy_freehand_agent` returns `None`, preserves 400-char `stderr` messages without cutting at 240, and extracts `input_tokens`/`output_tokens`.
2. `CodexAppServerSession` sends `"sandbox": "danger-full-access"`, `"approvalPolicy": "never"`, `"baseInstructions": ...`, and `"config": {"mcp_servers": {}}` on `thread/start` (no `developerInstructions`, no interactive confirmation).
3. Replace read-only / interactive-approval assertions in `test_permissions.py` with always-YOLO invariants (unsolicited approval RPCs are declined/unsupported without prompting `input_fn`, `agy` uses `--dangerously-skip-permissions`, Codex uses `danger-full-access` + `approvalPolicy: "never"`).

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest test_freehand test_permissions -v`
Expected: FAIL (`--dangerously-skip-permissions` and `baseInstructions` not yet passed).

- [ ] **Step 3: Implement stripped-down OAuth overrides in `providers.py` and update `test_providers.py` Codex assertions**

- Implement `_ensure_agy_freehand_agent`, update `_stream_google_oauth` and `_call_google_oauth` / `_call_chatgpt_oauth` to YOLO flags, update `CodexAppServerSession._ensure_thread` to use `baseInstructions`, `danger-full-access`, `approvalPolicy: "never"`, and `config: {"mcp_servers": {}}`, and extract `input_tokens` / `output_tokens` in `CodexAppServerSession.run_turn` (`usage.get("total")` `inputTokens` / `outputTokens`) and `_stream_google_oauth` (`usage.get("input_tokens")` / `usage.get("output_tokens")`).
- Update `stream_model_messages` for `google_oauth` to pass `format_messages_for_cli(messages, system_prompt="")` + `system_prompt=system_prompt` to `_stream_google_oauth` so `system_prompt` lives in `vela-freehand.md` (and is only prepended to `-p` if `_ensure_agy_freehand_agent` returns `None`).
- Update `test_providers.py` where `test_persist_reuses_codex_thread_without_replaying_history` or `developerInstructions` / `sandbox == "read-only"` were asserted.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest test_freehand test_permissions test_providers -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add providers.py test_freehand.py test_permissions.py test_providers.py
git commit -m "Use stripped-down YOLO overrides for Codex and Antigravity OAuth"
```

---

### Task 4: Freehand Session Prompt, `transcript.json` Lifecycle, Runtime Meter, and UI/Docs Cleanup

**Files:**
- Modify: `vela.py`
- Modify: `vela_commands.py`
- Modify: `vela_terminal.py`
- Modify: `DESIGN.md`
- Modify: `README.md`
- Modify: `test_freehand.py`
- Modify: `test_commands.py`
- Modify: `test_package.py`
- Modify: `test_terminal.py`
- Modify: `test_vela.py`
- Modify: `test_vela_truncation.py`

**Interfaces:**
- Consumes: `load_valid_transcript`, `stream_model_messages(..., transcript_path=...)` from Tasks 2–3.
- Produces:
  - `vela.build_freehand_prompt(cwd: Path, transcript_path: Path) -> str` (100–220 words, includes `"Nothing else is decided for you"`).
  - `vela.format_runtime_meter(*, turn: int, context_chars: int, last_tokens: int | None, last_in: int | None, last_out: int | None, session_tokens: int, session_usd: float, last_elapsed_s: float) -> str`
  - `VelaSession` without `sandbox`, `persist_enabled`, `/mode`, `--mode`, or `/persist`; writes/syncs `self.transcript_path` (`self.data_dir / "runtime" / f"transcript-{os.getpid()}-{id(self)}.json"`) lazily on active turns and deletes it on `close()` / `_reset_chat()`.

- [ ] **Step 1: Write failing tests in `test_freehand.py` (`FreehandSessionTests`) and update `test_commands.py`, `test_vela.py`, `test_terminal.py`, `test_vela_truncation.py`**

Add tests asserting:
1. `build_freehand_prompt` is between 80 and 230 words, includes `cwd`, `transcript_path`, `bash`, `timeout_seconds`, and `"Nothing else is decided for you"`, and contains no `VELA_DONE` / `VELA_CONTINUE` markers.
2. `VelaSession` creates `self.transcript_path` during a turn, syncs `self.messages` (and resets `codex_session` thread) when `stream_model_messages` returns `transcript_messages` or when `transcript_path` is modified, updates `transcript_path` on `/undo` and `/trim`, and removes `transcript_path` on `/new` and `close()`.
3. Turn 2 feeds `format_runtime_meter(...)` into the model context (appended to `system_prompt` for API models; prepended to user turn input for warm Codex threads so `baseInstructions` stays stable and reuses the thread) and renders `13,974 tok (13,950 in / 24 out)` in the terminal meter when `input_tokens` and `output_tokens` are present.
4. `/mode` and `/persist` are removed from `COMMANDS` (`vela.py --commands` has neither `/mode` nor `/persist`), `/plan` and `/review` keep their prompt prefixes without changing capabilities, and `/cwd` changes folders without printing a read-only warning.

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest discover -v`
Expected: FAIL (`AttributeError: module 'vela' has no attribute 'build_freehand_prompt'`).

- [ ] **Step 3: Implement Freehand session, meter, transcript lifecycle, command cleanup, and docs**

- Update `vela.py`: implement `build_freehand_prompt` and `format_runtime_meter`; manage `self.transcript_path` lazily (so chats with 0 completed turns or local-only commands don't create `self.data_dir` prematurely, preserving `test_save`'s assertion before saving); track `self.turn_count`, `self.session_usd`, `self.last_turn_stats`; format `(X in / Y out)` in terminal meter; remove `--mode`, `TASK_PROMPT`, `PERSIST_LIMIT`, and Codex `confirm` callback.
- Update `vela_commands.py`: remove `mode`, `permissions` alias, and `persist` from `GROUPS`/`ALIASES`/`_command`; sync or unlink `self.transcript_path` in `_reset_chat`, `/undo`, `/trim`, `/resume`; show `Tools: bash (yolo)` in `/context`.
- Update `vela_terminal.py`: simplify `Footer.text()` to drop `sandbox` and `persist_enabled`.
- Update `DESIGN.md` and `README.md` to reflect the Freehand + Pi always-YOLO architecture.

- [ ] **Step 4: Run full verification suite**

Run:
```bash
python -m unittest discover -v
python vela.py --commands
```
Expected: All unit tests PASS (`OK`), `test_package.py` passes clean install check, and `vela.py --commands` exits `0`.

- [ ] **Step 5: Commit**

```bash
git add vela.py vela_commands.py vela_terminal.py DESIGN.md README.md test_freehand.py test_commands.py test_terminal.py test_vela.py test_vela_truncation.py
git commit -m "Adopt Freehand prompt, editable transcript, runtime meter, and always-YOLO UX"
```
