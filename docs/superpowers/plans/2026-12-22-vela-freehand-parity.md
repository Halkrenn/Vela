# Vela FreeHand-Parity & Benchmark Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade Vela to compete directly with Microsoft Research's FreeHand on prefix caching, unlimited autonomous execution, universal provider flexibility (`openai_compat:` + all OAuth/API providers), headless benchmark telemetry, full-context editable `transcript.json`, live `bash` streaming, and multimodal image attachments.

**Architecture:** Two milestones inside Vela's existing zero-dependency flat Python stdlib layout (`vela.py`, `providers.py`, `vela_commands.py`, `vela_terminal.py`) plus a new offline `tests/` suite. Milestone 1 ships prefix caching, unlimited rounds / Anthropic `max_tokens` / `openai_compat:`, and headless benchmark CLI; Milestone 2 ships full-context `transcript.json`, live `bash` output streaming, and image attachments.

**Tech Stack:** Python 3.10+ standard library only (`urllib`, `subprocess`, `threading`, `json`, `base64`, `mimetypes`, `unittest`).

**Spec:** [2026-12-22-vela-freehand-parity-design.md](file:///C:/Users/bgonn/Desktop/Vela/docs/superpowers/specs/2026-12-22-vela-freehand-parity-design.md)

## Global Constraints

- Python 3.10+ stdlib only; zero third-party packages.
- Preserve flat runtime file layout (`vela.py`, `providers.py`, `vela_commands.py`, `vela_terminal.py`, `vela.bat`); new tests live under `tests/`.
- Cross-platform: must work on Windows (`powershell.exe` / Git Bash, `taskkill /T /F /PID`, UTF-8) and POSIX (`bash` / `/bin/sh`, `os.killpg`).
- Backwards-compatible with existing `.env`, `.vela_state.json`, and legacy plain `{"role", "content"}` `/save` + `/resume` snapshots.
- Keep `build_freehand_prompt()` minimalist and non-prescriptive (~130 words); never emit TUI ANSI codes or block for input in headless mode.
- Workspace `C:\Users\bgonn\Desktop\Vela` is not a git repository; verify every task with `python -m unittest`.

## Review Focus

1. **Stale `cache_control` breakpoint overflow on multi-round Anthropic/OpenRouter turns:** After >4 tool rounds, failing to strip older `cache_control` markers from earlier rounds causes Anthropic HTTP 400 (`max 4 cache_control blocks`). Pinned in Task 2.
2. **Broken tool-call pairs after model edits `transcript.json` mid-turn:** If the model prunes an assistant `tool_calls` message while leaving its `tool` result (or vice versa), OpenAI/Anthropic/Gemini return HTTP 400 unless payload builders sanitize orphaned tool entries. Pinned in Task 6.
3. **`--timeout` firing while a long `bash` command is mid-flight:** If the turn deadline is only checked between rounds instead of clamping the active subprocess timeout, a single long command blows past `--timeout` and hangs benchmark runs. Pinned in Task 5 & Task 7.
4. **Windows `OPENAI_COMPAT_BASE_URL` trailing slash / full path variants & empty API key:** Users pass `http://localhost:11434/v1`, `http://localhost:11434/v1/`, or `http://localhost:11434/v1/chat/completions` with no key; mis-joining URLs or sending `Authorization: Bearer ` fails local servers. Pinned in Task 4.
5. **Non-UTF-8 / oversized / missing image attachments or stale `/attach` state on error:** Passing a missing file, >20 MB image, or unsupported MIME type must fail fast cleanly, and failed turns must not silently lose or corrupt message state. Pinned in Task 8.

---

## Milestone 1: Prefix Caching, Unlimited Execution + `openai_compat:`, and Headless Benchmarking

### Task 1: Static System Prompt, Env Propagation & Persisted Turn Prefixes

**Files:**
- Modify: `vela.py:28-66,455-585`
- Modify: `providers.py:540-598,1715-1775,1940-1985,2711-2769`
- Modify: `vela_commands.py:270-312`
- Test: `tests/test_caching_prompt.py`

**Interfaces:**
- Consumes: existing `VelaSession`, `providers._run_bash_tool`, `providers.CodexAppServerSession`, `providers._stream_google_oauth`
- Produces:
  - `vela.build_freehand_prompt(cwd: Path | None = None, transcript_path: Path | None = None) -> str` (returns 100% static prompt referencing `$VELA_TRANSCRIPT` / `$env:VELA_TRANSCRIPT` and `VELA_CWD`)
  - `vela.format_session_header(cwd: Path, transcript_path: Path) -> str` (`[session: cwd=... | os=... | transcript=...]`)
  - `vela.format_runtime_meter(*, turn, context_chars, last_tokens, last_in, last_out, last_cached=None, session_tokens, session_usd, last_elapsed_s) -> str`
  - `vela.strip_turn_prefixes(text: str) -> str` (strips leading `[runtime: ...]\n\n` or `[session: ...]\n\n` for `/retry`)
  - `providers._run_bash_tool(command, cwd, timeout_seconds=120, on_event=None, transcript_path=None)` injecting `VELA_TRANSCRIPT` and `VELA_CWD` into subprocess `env`

- [ ] **Step 1: Write failing tests in `tests/test_caching_prompt.py`**

Tests to include:
- `test_freehand_prompt_is_byte_identical_across_cwds_and_transcripts`: calling `build_freehand_prompt(Path("/a"), Path("/tmp/t1.json"))` and `build_freehand_prompt(Path("/b"), Path("/tmp/t2.json"))` returns identical strings containing `VELA_TRANSCRIPT` and no `/a`, `/b`, `t1.json`, or `t2.json`.
- `test_runtime_meter_includes_cached_tokens`: `format_runtime_meter(..., last_tokens=12400, last_in=11200, last_out=1200, last_cached=9800, ...)` contains `11,200 in [9,800 cached] / 1,200 out`.
- `test_turn_persists_session_and_runtime_prefixes_keeping_system_prompt_static`: mock `providers.stream_model_messages` across 3 turns on `openrouter:test/model`; assert `system_prompt` is identical across all 3 turns, Turn 1 `messages[0]["content"]` starts with `[session: ` and stays unchanged in Turn 2 & Turn 3, Turn 2 `messages[2]["content"]` starts with `[runtime: ` and stays unchanged in Turn 3.
- `test_retry_strips_prior_runtime_prefix`: after 2 turns, `/retry` resends Turn 2 user prompt without duplicating `[runtime: ...]`.
- `test_bash_tool_injects_vela_env_vars`: `_run_bash_tool` runs a one-line python print of `os.environ.get("VELA_TRANSCRIPT")` and `os.environ.get("VELA_CWD")` and asserts both match passed paths.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_caching_prompt -v`
Expected: FAIL (prompt embeds `cwd`/`transcript_path`, `format_runtime_meter` lacks `last_cached`, `system_prompt` mutates on turn 2).

- [ ] **Step 3: Implement static prompt, env injection, and persisted prefixes**

- Update `build_freehand_prompt` in `vela.py` to return a static ~130-word string mentioning `VELA_TRANSCRIPT` (`$VELA_TRANSCRIPT` / `$env:VELA_TRANSCRIPT`) and workspace working directory.
- Add `format_session_header` and `strip_turn_prefixes` in `vela.py`; extend `format_runtime_meter` with `last_cached: int | None = None`.
- Update `VelaSession._turn` in `vela.py` to store the Turn 1 `[session: ...]` prefix or Turn 2+ `[runtime: ...]` prefix directly on `self.messages[-1]["content"]`, always pass static `base_prompt` as `system_prompt`, track `last_cached` in `self.last_turn_stats` and `self.session_cached_tokens`, and display cached tokens in the terminal turn summary and `/usage`.
- Update `/retry` in `vela_commands.py` to pass `strip_turn_prefixes(previous[0]["content"])` to `_chat`.
- Update `_run_bash_tool`, `CodexAppServerSession` (passing `transcript_path` into subprocess `env`), and `_stream_google_oauth` in `providers.py` to inject `VELA_CWD` and `VELA_TRANSCRIPT` into child `env`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests.test_caching_prompt -v`
Expected: PASS (all 5 tests).

---

### Task 2: Provider Prompt Caching (`anthropic_api` & `openrouter:anthropic/*`), Thinking Replay & Cached-Token Telemetry

**Files:**
- Modify: `providers.py:1810-1895,2227-2769`
- Test: `tests/test_provider_caching.py`

**Interfaces:**
- Consumes: `providers._stream_sse_api`, `providers._iter_sse_json`, `providers.CodexAppServerSession`
- Produces:
  - `providers._apply_anthropic_cache_breakpoints(system_parts, tools_payload, full_msgs) -> tuple[list[dict], list[dict], list[dict]]` (marks system, last tool, and final message's last block with `cache_control: {"type": "ephemeral"}`, stripping any earlier markers so total <= 3)
  - `providers._apply_openrouter_claude_cache(msgs: list[dict], slug: str) -> list[dict]` (for `slug.lower().startswith("anthropic/")` only: wraps system + final message content in multipart text block with `cache_control: {"type": "ephemeral"}`, stripping prior markers)
  - `stream_model_messages(...)` return dict gains `cached_tokens: int | None`, `cache_write_tokens: int | None`, `tool_rounds: int`, `tool_calls: int`
  - Optional `VELA_THINKING_BUDGET` env var on `anthropic_api:` sending `"thinking": {"type": "enabled", "budget_tokens": N}` and ensuring `max_tokens > N`

- [ ] **Step 1: Write failing tests in `tests/test_provider_caching.py`**

Tests to include:
- `test_anthropic_cache_breakpoints_across_six_tool_rounds`: simulate 6 tool rounds via mocked `_iter_sse_json` + `_execute_bash_call`; verify every request has `system` as list with `cache_control`, `tools[-1]` with `cache_control`, and total `cache_control` blocks across the entire payload never exceeds 3 (Review Focus #1).
- `test_anthropic_usage_normalizes_input_and_cached_tokens`: mock Anthropic `message_start` (`input_tokens=200, cache_read_input_tokens=5000, cache_creation_input_tokens=300`) + `message_delta` (`output_tokens=150`); assert `input_tokens == 5500`, `cached_tokens == 5000`, `cache_write_tokens == 300`, `output_tokens == 150`, `tokens == 5650`.
- `test_anthropic_replays_thinking_blocks_and_honors_thinking_budget`: set `VELA_THINKING_BUDGET=4000`, simulate SSE `thinking` block (`thinking_delta` + `signature_delta`) + `tool_use`; assert request payload includes `thinking: {"type": "enabled", "budget_tokens": 4000}`, `max_tokens > 4000`, and round 2 echoes `{"type": "thinking", "thinking": ..., "signature": ...}` before `tool_use`.
- `test_openrouter_claude_gets_cache_control_but_non_claude_does_not`: verify `openrouter:anthropic/claude-sonnet-4` gets multipart `cache_control` blocks (capped <= 2 markers on multi-round), while `openrouter:openai/gpt-5` keeps plain string `content` with no `cache_control`.
- `test_openai_and_gemini_extract_cached_tokens_and_tool_counts`: mock OpenAI `usage.prompt_tokens_details.cached_tokens=800` and Gemini `usageMetadata.cachedContentTokenCount=900`; assert `cached_tokens`, `tool_rounds`, and `tool_calls` are accurately returned.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_provider_caching -v`
Expected: FAIL.

- [ ] **Step 3: Implement caching helpers, thinking replay, and usage normalization in `providers.py`**

- Add `_strip_cache_control` / `_apply_anthropic_cache_breakpoints` / `_apply_openrouter_claude_cache`.
- Update `anthropic_api` branch in `_stream_sse_api` to apply breakpoints, track `thinking` blocks (`thinking_delta` + `signature_delta`), optionally attach `thinking` request parameter from `VELA_THINKING_BUDGET`, and aggregate `cache_read_input_tokens` / `cache_creation_input_tokens`.
- Update `openrouter` / `openai_api` / `gemini_api` / `CodexAppServerSession` usage extractors to capture `cached_tokens` (and `tool_rounds`, `tool_calls`).

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests.test_provider_caching -v`
Expected: PASS (all 5 tests).

---

### Task 3: Unlimited Tool Rounds & Configurable High `max_tokens`

**Files:**
- Modify: `providers.py:35-50,2445-2769`
- Test: `tests/test_limits.py`

**Interfaces:**
- Consumes: `providers._stream_sse_api`, `providers.stream_model_messages`
- Produces:
  - `providers.DEFAULT_MAX_TOOL_ROUNDS = 0` (`MAX_TOOL_ROUNDS = 0` alias)
  - `providers.DEFAULT_ANTHROPIC_MAX_TOKENS = 16384`
  - `providers._resolve_max_rounds(explicit: int | None, env_path: Path) -> int`
  - `providers._resolve_max_tokens(provider: str, env_path: Path) -> int | None`
  - `stream_model_messages(..., max_rounds: int | None = None)` and `_stream_sse_api(..., max_rounds: int | None = None)`

- [ ] **Step 1: Write failing tests in `tests/test_limits.py`**

Tests to include:
- `test_unlimited_rounds_exceeds_64`: mock 70 sequential `bash` tool rounds followed by final text reply with default `max_rounds=None`; assert all 70 rounds execute (`tool_rounds == 70`, `tool_calls == 70`, `warning == ""`).
- `test_explicit_max_rounds_stops_with_finish_reason_max_rounds`: pass `max_rounds=3` against an infinite tool-calling mock; assert loop stops after 3 rounds with `finish_reason == "max_rounds"` and `warning` mentioning `3`.
- `test_anthropic_default_max_tokens_is_16384_and_env_overridable`: assert default Anthropic payload sends `max_tokens == 16384`; with `VELA_MAX_TOKENS=32768`, Anthropic sends `32768` and OpenAI/OpenRouter includes `max_tokens == 32768`; without `VELA_MAX_TOKENS`, OpenAI omits `max_tokens`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_limits -v`
Expected: FAIL (`MAX_TOOL_ROUNDS` caps at 64, Anthropic sends 4096).

- [ ] **Step 3: Implement unlimited rounds & `max_tokens` resolution in `providers.py`**

- Replace `for round_idx in range(MAX_TOOL_ROUNDS):` loops in OpenAI/OpenRouter, Gemini, and Anthropic SSE branches with `while max_rounds <= 0 or round_idx < max_rounds:` loops, setting `finish_reason = "max_rounds"` and `loop_warning = f"Reached maximum tool rounds ({max_rounds})."` when stopped by a positive `max_rounds` cap.
- Wire `_resolve_max_tokens` into all SSE branches (and ensure Anthropic `max_tokens` stays strictly greater than `VELA_THINKING_BUDGET` if both are set).

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests.test_limits -v`
Expected: PASS (all 3 tests).

---

### Task 4: Universal OpenAI-Compatible Provider (`openai_compat:`)

**Files:**
- Modify: `providers.py:25-35,965-1005,1120-1200,1360-1410,2440-2520,2711-2769`
- Modify: `vela.py:22-27,230-285,310-415`
- Modify: `vela_terminal.py:56-74`
- Test: `tests/test_openai_compat.py`

**Interfaces:**
- Consumes: `providers._stream_sse_api`, `providers.write_env_keys`, `VelaSession._canonical`
- Produces:
  - Provider ID `"openai_compat"` configured via `OPENAI_COMPAT_BASE_URL` (required) and `OPENAI_COMPAT_API_KEY` (optional)
  - `providers._compat_endpoints(base_url: str) -> tuple[str, str]` returning `(chat_completions_url, models_url)` cleanly handling trailing slashes and `/chat/completions` suffix
  - `/login compat` & `/logout compat` in `vela.py`

- [ ] **Step 1: Write failing tests in `tests/test_openai_compat.py`**

Tests to include:
- `test_compat_endpoint_normalization`: verifies `http://localhost:11434/v1`, `http://localhost:11434/v1/`, and `http://localhost:11434/v1/chat/completions` all normalize to `("http://localhost:11434/v1/chat/completions", "http://localhost:11434/v1/models")` (Review Focus #4).
- `test_compat_works_without_api_key_and_omits_auth_header`: `.env` has only `OPENAI_COMPAT_BASE_URL=http://localhost:11434/v1`; verify `get_all_provider_statuses` reports `openai_compat` as `authenticated=True`, `VelaSession._canonical("openai_compat:qwen2.5-coder")` succeeds, and `_stream_sse_api` sends NO `Authorization` header (Review Focus #4).
- `test_compat_sends_bearer_token_when_key_present_and_handles_missing_models_endpoint`: verify `Authorization: Bearer ...` when `OPENAI_COMPAT_API_KEY` is set, and `discover_all_models` gracefully returns `[]` if `/models` raises HTTP 404.
- `test_compat_login_and_logout_cli`: test `VelaSession._handle_login("compat")` and `_handle_logout("compat")` with mocked `input_fn`/`secret_fn`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_openai_compat -v`
Expected: FAIL (`openai_compat` rejected as unknown provider).

- [ ] **Step 3: Implement `openai_compat` in `providers.py`, `vela.py`, and `vela_terminal.py`**

- Add `OPENAI_COMPAT_BASE_URL` and `OPENAI_COMPAT_API_KEY` handling in `providers.py` (`get_all_provider_statuses`, `_fetch_openai_compat_models`, `discover_all_models`, `_resolve_provider_and_slug`, `_call_openai_compat_api`, `_stream_sse_api`, `logout_oauth`).
- Allow `"openai_compat"` in `VelaSession._canonical`, `_resolve_initial_model`, `/login` (option 5 / `compat`), `/logout`, and `vela_terminal.account_text`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests.test_openai_compat -v`
Expected: PASS (all 4 tests).

---

### Task 5: Headless & Benchmark CLI Mode (`-p`, `--output-format`, `--timeout`, `--max-rounds`, `--transcript-out`)

**Files:**
- Modify: `providers.py:540-598,2110-2142,2276-2769`
- Modify: `vela.py:455-660`
- Test: `tests/test_headless.py`

**Interfaces:**
- Consumes: Tasks 1–4 (`stream_model_messages`, `cached_tokens`, `tool_rounds`, `tool_calls`, `max_rounds`)
- Produces:
  - `providers.TurnExecutionError(RuntimeError)` carrying `.partial_result: dict[str, Any]` (tokens, cached_tokens, usd, tool_rounds, tool_calls, transcript_messages, elapsed_ms) so failures/timeouts/interrupts never lose telemetry
  - Hard wall-clock `timeout_s` deadline enforcement across `_stream_sse_api` rounds and `_run_bash_tool` (when `timeout_s > 0`; `0` = unlimited)
  - `vela.run_headless(session, prompt, *, output_format="text", timeout_s=0.0, max_rounds=0, transcript_out=None, images=None, stdout=None, stderr=None) -> int` returning exit code `0`, `1`, or `130`
  - CLI flags in `vela.main()`: `-p/--prompt`, `--output-format {text,json,stream-json}`, `--timeout`, `--max-rounds`, `--transcript-out`, `--image` (repeatable)

- [ ] **Step 1: Write failing tests in `tests/test_headless.py`**

Tests to include:
- `test_headless_text_mode_clean_stdout_and_stderr_traces`: runs `run_headless(..., output_format="text")`; asserts `stdout` contains ONLY the assistant reply, `stderr` gets `$ cmd` tool trace, exit code `0`.
- `test_headless_json_mode_schema_and_transcript_out`: runs `run_headless(..., output_format="json", transcript_out=tmp_path)`; parses `stdout` JSON and verifies every required field (`ok`, `model`, `provider`, `cwd`, `reply`, `elapsed_ms`, `tokens`, `input_tokens`, `output_tokens`, `cached_tokens`, `cache_write_tokens`, `usd`, `tool_rounds`, `tool_calls`, `finish_reason`, `warning`, `error`, `transcript`) and verifies `tmp_path` file matches `transcript`.
- `test_headless_stream_json_emits_ndjson_and_final_result`: asserts every line of `stdout` is valid JSON, contains `tool_start`, `delta`, `usage`, and ends with `{"type": "result", ...}`.
- `test_headless_timeout_clamps_active_bash_and_preserves_partial_telemetry`: runs a 2-round mock where round 1 succeeds (earning tokens) and round 2 invokes a slow `sleep` `bash` call with `--timeout 1`; asserts command is killed promptly (~1s), exit code is `1`, `ok` is `false`, `error` mentions timeout, partial `tokens` & `tool_rounds` are preserved, and `--transcript-out` is still written (Review Focus #3).
- `test_headless_max_rounds_exits_zero_with_warning`: hitting `--max-rounds 1` exits `0`, `ok: true`, `finish_reason: "max_rounds"`, non-empty `warning`.
- `test_headless_keyboard_interrupt_exits_130_with_partial_telemetry`: raising `KeyboardInterrupt` mid-turn exits `130`, `ok: false`, and writes `--transcript-out`.
- `test_cli_stdin_piping_triggers_headless_mode`: calling `vela.main()` with piped stdin and `--output-format json` executes without launching `Terminal`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_headless -v`
Expected: FAIL (`run_headless` / CLI flags not defined).

- [ ] **Step 3: Implement hard deadline enforcement, `TurnExecutionError`, and `run_headless` / CLI flags**

- Add `TurnExecutionError` in `providers.py`; thread `deadline: float | None` (computed when `timeout_s and timeout_s > 0`, `None` when `timeout_s <= 0`) through `_stream_sse_api`, `_iter_sse_json`, and `_run_bash_tool` (clamping command timeout to remaining deadline and raising `TimeoutError` wrapped in `TurnExecutionError` with partial stats).
- Default interactive `VelaSession._turn` timeout to `0.0` (unlimited) unless configured via `--timeout`.
- Implement `run_headless()` and update `argparse` in `vela.main()` (handling `-p -` and non-TTY stdin automatically, never opening `Terminal` or `LiveSpinner` in headless mode).

- [ ] **Step 4: Run full Milestone 1 test suite**

Run: `python -m unittest discover -s tests -v`
Expected: PASS (all Milestone 1 tests green).

---

## Milestone 2: Full-Context Editable Transcript, Live `bash` Streaming & Image Attachments

### Task 6: Full-Context Canonical `transcript.json` & Safe Mid-Turn Compaction

**Files:**
- Modify: `providers.py:2145-2708`
- Modify: `vela.py:190-215,455-585`
- Modify: `vela_commands.py:110-165,270-312`
- Test: `tests/test_transcript.py`

**Interfaces:**
- Consumes: Task 1–5 (`_stream_sse_api`, `VelaSession._sync_transcript`)
- Produces:
  - Canonical transcript entry types accepted by `providers.parse_valid_transcript(raw_text) -> list[dict[str, Any]] | None`:
    - `{"role": "user", "content": str, "images"?: list[dict]}`
    - `{"role": "assistant", "content": str, "tool_calls"?: list[dict], "thinking"?: list[dict]}`
    - `{"role": "tool", "tool_call_id": str, "name": str, "content": str}`
  - `providers._sanitize_canonical_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]` (fixes orphaned `tool` results or dangling `tool_calls` after manual model edits)
  - Unified `_build_openai_messages`, `_build_anthropic_messages`, `_build_gemini_contents` converting directly from canonical messages

- [ ] **Step 1: Write failing tests in `tests/test_transcript.py`**

Tests to include:
- `test_transcript_contains_intra_turn_tool_calls_and_results`: during a 2-round `bash` turn, inspect `transcript.json` from inside round 2's bash call; assert round 1's assistant `tool_calls` and `tool` result entries are already written to `transcript.json`.
- `test_mid_turn_pruning_shrinks_next_round_payload`: in round 1 a bash call outputs 20,000 chars; in round 2 a bash call rewrites `$VELA_TRANSCRIPT` replacing that 20,000-char tool output with `"[pruned]"`; assert round 3's API request payload contains `"[pruned]"` and NOT the 20,000-char output.
- `test_orphaned_tool_entries_sanitized_across_all_providers`: pass a manually corrupted canonical transcript where (a) a `tool` result's matching `tool_calls` was deleted and (b) an assistant `tool_calls` has no matching `tool` result; assert `_build_openai_messages`, `_build_anthropic_messages`, and `_build_gemini_contents` all produce valid alternating/paired payloads with zero orphaned IDs (Review Focus #2).
- `test_legacy_plain_transcript_and_save_resume_history_export`: verify legacy plain `{"role", "content"}` JSON still loads, structured transcripts round-trip through `/save` + `/resume`, and `/history` + `/export` render tool calls cleanly.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_transcript -v`
Expected: FAIL (`parse_valid_transcript` rejects `role == "tool"`, `active_suffix` is not synced to `transcript.json`).

- [ ] **Step 3: Implement unified canonical transcript loop & sanitizers**

- Upgrade `parse_valid_transcript` in `providers.py` to validate both legacy plain entries and canonical `tool_calls` / `tool` / `thinking` / `images` entries.
- Implement `_sanitize_canonical_messages` and update `_build_openai_messages`, `_build_anthropic_messages`, and `_build_gemini_contents` to render canonical messages directly (preserving Gemini `thoughtSignature` and Anthropic `thinking` blocks).
- Refactor `_stream_sse_api` to operate on a single `canonical_messages` list synced atomically to `transcript_path` before and after tool execution; if the model edits `transcript_path` during a bash call, adopt the valid edited list and append the just-completed tool call/result (unless already reflected), syncing again before the next round.
- Update `VelaSession`, `/save`, `/resume`, `/history`, `/export`, `/context`, `/undo`, `/trim`, and `/retry` in `vela.py` and `vela_commands.py` to handle structured entries cleanly (counting logical user turns accurately).

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests.test_transcript -v`
Expected: PASS (all 4 tests).

---

### Task 7: Live `bash` Output Streaming

**Files:**
- Modify: `providers.py:540-605`
- Modify: `vela.py:485-535`
- Test: `tests/test_bash_streaming.py`

**Interfaces:**
- Consumes: `providers._run_bash_tool`, `providers._kill_process_tree`
- Produces:
  - Incremental `{"type": "tool_output", "chunk": str}` events emitted while subprocess is running
  - Final `{"type": "tool_end", "exit_code": int, "timed_out": bool, "elapsed_ms": int}` event emitted on command completion

- [ ] **Step 1: Write failing tests in `tests/test_bash_streaming.py`**

Tests to include:
- `test_bash_streams_chunks_incrementally_before_exit`: run a Python one-liner that prints `"line1\n"`, flushes, sleeps 0.3s, prints `"line2\n"`; capture `(timestamp, event)` pairs and assert `tool_output` for `"line1"` arrives at least 0.15s before `tool_end`, followed by `tool_end` with `exit_code == 0, timed_out == False`.
- `test_bash_streaming_enforces_timeout_and_head_tail_cap`: (a) verify timeout kills the process tree and emits `tool_end` with `timed_out == True` (Review Focus #3); (b) verify 50,000 chars of output is still returned truncated to `BASH_MAX_OUTPUT_CHARS` (head + tail).
- `test_interactive_and_stream_json_handle_tool_output_events`: verify `VelaSession._turn` prints compact output without crashing spinner/header logic, and `run_headless(output_format="stream-json")` forwards `tool_output` and `tool_end` lines.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_bash_streaming -v`
Expected: FAIL (no `tool_output` or `tool_end` events emitted).

- [ ] **Step 3: Implement reader-thread streaming in `_run_bash_tool` and wire display in `vela.py`**

- Replace `proc.communicate(timeout=...)` with a background reader thread reading from `proc.stdout` into a buffer and emitting `tool_output` events incrementally, while the main thread waits on `proc.wait(timeout=...)` (handling `TimeoutExpired` and `KeyboardInterrupt` via `_kill_process_tree`, joining the reader thread cleanly, and always emitting `tool_end`).
- Handle `tool_output` and `tool_end` in `VelaSession._turn` (showing throttled/indented preview lines cleanly in interactive mode) and in `run_headless`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests.test_bash_streaming -v`
Expected: PASS (all 3 tests).

---

### Task 8: Multimodal Image Attachments (`/attach` & `--image`)

**Files:**
- Modify: `providers.py:2220-2350,2440-2769`
- Modify: `vela_commands.py:13-55,191-265`
- Modify: `vela.py:165-190,455-515,620-660`
- Test: `tests/test_images.py`

**Interfaces:**
- Consumes: Task 5 (`--image` CLI flag), Task 6 (canonical `images` field on user messages)
- Produces:
  - `providers.load_image_attachment(path: Path | str) -> dict[str, str]` returning `{"path": str(abs_path), "mime": str, "data_b64": str}` (validates exists, MIME in `{image/png, image/jpeg, image/webp, image/gif}`, size <= 20 MB)
  - `providers.validate_image_path(path: Path | str) -> dict[str, str]` returning lightweight `{"path": str(abs_path), "mime": str}` (stored in `transcript.json` so raw base64 never bloats the editable file)
  - `/attach [path|clear]` command in `vela_commands.py` queuing images onto `session.pending_images`

- [ ] **Step 1: Write failing tests in `tests/test_images.py`**

Tests to include:
- `test_image_validation_errors`: missing path, `.txt` unsupported MIME, and >20 MB file each raise `ValueError` with a clear message (Review Focus #5).
- `test_provider_image_encoding_openai_anthropic_gemini_and_oauth`: create a valid 1x1 PNG in a temp dir and attach to a user message; verify:
  - OpenAI / OpenRouter / `openai_compat` builds multipart `content` with `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`.
  - Anthropic builds `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ...}}`.
  - Gemini builds `{"inlineData": {"mimeType": "image/png", "data": ...}}`.
  - `format_messages_for_cli` (used by Codex/AGY) includes `[attached image: <abs_path>]`.
- `test_transcript_stores_path_ref_not_base64`: verify `transcript.json` contains `{"path": ..., "mime": "image/png"}` without `data_b64`.
- `test_attach_command_and_headless_image_flag`: test `/attach <png>`, `/attach` listing, `/attach clear`, consumption on next turn, and `run_headless(..., images=[png])`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests.test_images -v`
Expected: FAIL (`load_image_attachment` and `/attach` not defined).

- [ ] **Step 3: Implement image validation, provider encoding, `/attach`, and `--image` wiring**

- Add `validate_image_path` and `load_image_attachment` in `providers.py`; encode canonical `msg["images"]` lazily inside `_build_openai_messages`, `_build_anthropic_messages`, `_build_gemini_contents`, and `format_messages_for_cli`.
- Add `"attach"` to `GROUPS["Conversation"]` in `vela_commands.py` and `self.pending_images: list[dict[str, str]] = []` in `VelaSession` (preserving `pending_images` if a turn fails before sending, clearing on `/new` or successful send).
- Wire `--image` validation in `vela.main()` and `run_headless()`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests.test_images -v`
Expected: PASS (all 4 tests).

---

### Task 9: Documentation & Full Regression Verification

**Files:**
- Modify: `README.md`
- Modify: `DESIGN.md`

- [ ] **Step 1: Update `README.md` and `DESIGN.md`**

Document:
- Static prompt + `$VELA_TRANSCRIPT` / `$VELA_CWD` env vars + Anthropic/OpenRouter Claude prompt caching + cached token readout.
- Unlimited tool rounds (`--max-rounds`, `VELA_MAX_ROUNDS`), Anthropic `max_tokens` (`VELA_MAX_TOKENS`), `VELA_THINKING_BUDGET`, and `openai_compat:` (`OPENAI_COMPAT_BASE_URL` / `OPENAI_COMPAT_API_KEY`, `/login compat`).
- Headless / benchmark CLI flags (`-p/--prompt`, `--output-format text|json|stream-json`, `--timeout`, `--max-rounds`, `--transcript-out`, `--image`) with example commands.
- Full-context `transcript.json`, live `bash` streaming, and `/attach`.

- [ ] **Step 2: Run full test suite & CLI smoke checks**

Run:
```powershell
python -m unittest discover -s tests -v
python vela.py --commands
python vela.py --help
```
Expected: All tests PASS with 0 failures/errors; `--commands` includes `/attach`; `--help` lists `-p`, `--output-format`, `--timeout`, `--max-rounds`, `--transcript-out`, `--image`.
