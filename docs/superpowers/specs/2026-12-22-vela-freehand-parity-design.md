# Vela FreeHand-Parity & Benchmark Upgrade Design

Date: 2026-12-22
Workspace: `C:\Users\bgonn\Desktop\Vela`

## 1. Intent & Why

Vela already implements the four core ideas of Microsoft Research's **FreeHand** (`microsoft/FreeHand`)—a minimalist non-prescriptive prompt, a single `bash` tool, an editable `transcript.json`, and a runtime meter—in a zero-dependency Python stdlib CLI with broad consumer OAuth + API-key support.

However, five concrete gaps currently prevent Vela from competing head-to-head with FreeHand on token cost, latency, long-horizon autonomy, and empirical evaluation:
1. Dynamic data in `system_prompt` busts provider prefix caches on every turn, and Anthropic prompt caching isn't enabled.
2. Hardcoded caps (`MAX_TOOL_ROUNDS = 64`, Anthropic `max_tokens = 4096`) prematurely halt deep autonomous turns, and generic OpenAI-compatible endpoints (local models, DeepSeek, Groq, vLLM, etc.) aren't first-class.
3. No headless/JSON CLI interface exists to script Vela or run reproducible benchmarks against FreeHand.
4. Intra-turn tool calls/outputs stay in memory (`active_suffix`) rather than in `transcript.json`, so mid-turn self-compaction cannot shrink bloated current-turn outputs.
5. `bash` output blocks until process exit (`proc.communicate`), and multimodal image input isn't supported.

The user's goal is **no artificial limits**, **maximum flexibility across subscriptions and API keys**, and **immediate priority on prefix caching + headless benchmarking** so Vela can be measured directly against FreeHand.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Prefix caching parity:** Byte-for-byte static `system_prompt` across turns and sessions; explicit Anthropic `cache_control` breakpoints; cached token tracking in the runtime meter, terminal footer, `/usage`, and headless JSON output.
- **Benchmark-ready headless CLI:** `-p/--prompt`, stdin piping, `--output-format text|json|stream-json`, `--timeout`, `--max-rounds`, `--transcript-out`, and deterministic exit codes.
- **No artificial caps + any OpenAI-compatible backend:** Unlimited tool rounds by default (optional override), configurable high Anthropic `max_tokens` (preserving extended-thinking blocks across tool rounds), and a new `openai_compat:` provider alongside all existing OAuth and API-key providers.
- **Full-context editable `transcript.json`:** Unified canonical message history including intra-turn tool calls and outputs, synced on every tool round so mid-turn pruning works on the active turn.
- **Live `bash` streaming & image attachments:** Incremental stdout/stderr streaming during shell execution, and stdlib-only local image attachments (`/attach`, `--image`).
- **Offline verification:** Comprehensive stdlib `unittest` suite under `tests/` mocking HTTP/SSE and subprocesses.

### Non-Goals
- Web UI (`freehand web`), desktop GUI app, or ACP IDE server (`freehand acp`).
- Adding any third-party Python dependencies (`pip` packages) or breaking the zero-dependency stdlib promise.
- Rewriting `codex app-server` or `agy` internals (Vela optimizes prompt stability, env propagation, and telemetry around them).

### Anti-Goals
- Breaking existing `.env`, `.vela_state.json`, `/save` + `/resume` plain-text snapshots, or Windows (`bash` / PowerShell fallback) execution.
- Bloating the minimalist FreeHand system prompt with prescriptive agent rules.
- Emitting interactive TUI ANSI sequences or blocking for input in headless/piped mode.

---

## 3. Constraints
- **Python 3.10+ stdlib only**—zero external packages.
- **Flat runtime layout preserved:** `vela.py`, `providers.py`, `vela_commands.py`, `vela_terminal.py`, `vela.bat`; new tests go under `tests/`.
- **Cross-platform:** Windows (`powershell.exe` / Git Bash, `taskkill /T /F /PID`, UTF-8) and POSIX (`bash` / `/bin/sh`, `os.killpg`).
- **Standalone folder:** No `.git` repo assumed in workspace.

---

## 4. Approaches Considered

1. **Two-stage upgrade in existing flat stdlib layout (Chosen):**
   - *Milestone 1:* Prefix caching (#1) + Unlimited rounds / Anthropic `max_tokens` / `openai_compat:` (#2) + Headless/JSON benchmark mode (#5).
   - *Milestone 2:* Full-context `transcript.json` (#3) + Live `bash` streaming & image attachments (#4).
   - *Why chosen:* Preserves Vela's zero-dep flat-file portability, delivers the user's top priorities (caching + benchmarking) first, and enables A/B measurement between Milestone 1 and Milestone 2.
2. **Single-shot all five upgrades in one pass:**
   - *Trade-off:* One pass through `providers.py`, but larger review surface and delays the first benchmark run.
3. **Refactor `providers.py` into a `vela/` package first:**
   - *Trade-off:* Cleaner module boundaries for adding many future OAuth adapters, but alters the flat-file distribution layout and delays benchmarking longest.

---

## 5. Detailed Design — Milestone 1 (Caching, Unlimited + Flexible Providers, Headless Benchmark)

### 5.1 Static System Prompt & Prefix Caching
- **`build_freehand_prompt()`** ([vela.py](file:///C:/Users/bgonn/Desktop/Vela/vela.py)):
  - Becomes **100% static** across turns and sessions (no embedded PID/session transcript path, no embedded `cwd`, no appended runtime meter).
  - Tells the model its live transcript path is available in the environment variable `VELA_TRANSCRIPT` (`$VELA_TRANSCRIPT` in bash / `$env:VELA_TRANSCRIPT` in PowerShell) and its workspace is the shell's current working directory (`VELA_CWD`).
  - Keep existing `build_freehand_prompt(cwd=None, transcript_path=None)` signature with optional defaults so any callers don't break, while returning the constant prompt string.
- **Subprocess environment propagation:**
  - `_run_bash_tool()` sets `VELA_TRANSCRIPT` (when provided) and `VELA_CWD` in the child process environment (copied from `os.environ`).
  - `CodexAppServerSession` and `_stream_google_oauth` also receive `VELA_TRANSCRIPT` and `VELA_CWD` in their subprocess `env`.
- **Dynamic context placement (preserving prefix cache across ALL turns):**
  - **Builder call:** Bake Turn 1's `[session: cwd=<cwd> | os=<platform> | transcript=<path>]` and Turn 2+'s `[runtime: ...]` prefix directly into the persisted user message stored in `self.messages` (and `transcript.json`) rather than injecting them ephemerally. This guarantees byte-for-byte prefix immutability across turns, tool rounds, and `/resume` for stateless API providers (ephemeral injection would drop Turn 1's header on Turn 2 and bust the cache). `/retry` strips any prior `[runtime: ...]` prefix before recomputing a fresh one.
  - `system_prompt` and all earlier messages in the conversation remain byte-for-byte immutable unless the model intentionally edits `transcript.json`.
- **Anthropic & OpenRouter Claude prompt caching + extended thinking:**
  - On `anthropic_api`: send `system` as `[{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]`, add `"cache_control": {"type": "ephemeral"}` to the `bash` tool schema entry, and place `"cache_control": {"type": "ephemeral"}` on the last content block of the final message in `full_msgs` before each request (stripping any stale marker from earlier rounds so Anthropic's 4-breakpoint limit is never exceeded).
  - **Builder call (OpenRouter Claude caching):** On `openrouter:` when the model slug targets Anthropic (`slug.lower().startswith("anthropic/")`), automatically wrap the system prompt and latest user/tool turn content as multipart text blocks with `"cache_control": {"type": "ephemeral"}` (stripping prior round markers) so Claude models routed through OpenRouter actually achieve prefix caching. Never apply this transformation to non-Anthropic OpenRouter slugs or `openai_compat:`.
  - Capture Anthropic `thinking` blocks (`content_block_start` with `type == "thinking"`, accumulating `thinking_delta` and `signature_delta`) and replay them verbatim before `tool_use` blocks in `assistant_content` on subsequent tool rounds.
  - **Builder call (extended thinking opt-in):** Always replay received `thinking` blocks defensively, and support optional `VELA_THINKING_BUDGET=<int>` (env var) on `anthropic_api:` to send `"thinking": {"type": "enabled", "budget_tokens": N}` (automatically ensuring `max_tokens > budget_tokens`). Leave unset by default so non-thinking models and endpoints never error.
- **Cached token extraction & display:**
  - OpenAI / OpenRouter / `openai_compat`: read `usage.prompt_tokens_details.cached_tokens` (fallback `usage.cache_read_input_tokens`).
  - Anthropic: read `usage.cache_read_input_tokens` and `usage.cache_creation_input_tokens`; compute `total_in = input_tokens + cache_read + cache_creation` so input counts are apples-to-apples across providers.
  - Gemini API: read `usageMetadata.cachedContentTokenCount`.
  - Codex (`chatgpt_oauth`): read `cachedInputTokens` from `thread/tokenUsage/updated` when present.
  - Surface `cached_tokens` and `cache_write_tokens` in `stream_model_messages()` results, `format_runtime_meter()` (e.g., `last=12,400 tok (11,200 in [9,800 cached] / 1,200 out)`), interactive turn footer, `/usage`, and headless JSON output.

### 5.2 Removing Limits & Adding `openai_compat:`
- **Unlimited tool rounds by default:**
  - Replace hardcoded `MAX_TOOL_ROUNDS = 64` with `DEFAULT_MAX_TOOL_ROUNDS = 0` (`0` = unlimited).
  - Accept `max_rounds: int | None = None` in `_stream_sse_api()` / `stream_model_messages()` and resolve from explicit arg -> `VELA_MAX_ROUNDS` env var -> `0` (unlimited). When `max_rounds > 0`, stop after `max_rounds` rounds with the existing warning.
  - Keep `MAX_TOOL_ROUNDS` exported as `0` (or alias) if any external code inspects it.
- **Anthropic `max_tokens`:**
  - Raise default from `4096` to `16384` (`DEFAULT_ANTHROPIC_MAX_TOKENS = 16384`), overridable via `VELA_MAX_TOKENS` env var (positive integer). For OpenAI/OpenRouter/Gemini/`openai_compat`, only include `max_tokens` / `maxOutputTokens` if `VELA_MAX_TOKENS` is explicitly set.
- **OpenAI-Compatible Provider (`openai_compat:`):**
  - Add `"openai_compat"` to known providers in `vela.py` (`VelaSession._canonical`) and `providers.py`.
  - Env vars: `OPENAI_COMPAT_BASE_URL` (required for status `authenticated=True`, trailing `/` stripped; if URL does not end with `/chat/completions`, append `/chat/completions` for completions and `/models` for discovery) and `OPENAI_COMPAT_API_KEY` (optional; omit `Authorization` header if empty so local Ollama/vLLM/LM Studio work with no key).
  - Add `/login compat` (or option 5 in `/login`) to interactively set `OPENAI_COMPAT_BASE_URL` and optional `OPENAI_COMPAT_API_KEY` in `.env`, plus `/logout compat`.
  - Reuse the OpenAI/OpenRouter streaming SSE + `bash` tool loop in `_stream_sse_api()`.
  - Model discovery: `GET {base_url}/models`; if the endpoint returns 404/error, return an empty list without failing discovery for other providers (users can always select directly via `/model openai_compat:<slug>` or `--model openai_compat:<slug>`).

### 5.3 Headless & Benchmark Mode (`vela.py`)
- **New CLI flags:**
  - `-p, --prompt TEXT`: run a single prompt non-interactively and exit. If `-p -` is passed, or if `-p` is omitted and `not sys.stdin.isatty()`, read the prompt from `sys.stdin`.
  - `--output-format {text,json,stream-json}` (default `text`, headless only).
  - `--timeout SECONDS` (float, default `0` = no turn timeout in both interactive and headless modes unless explicitly passed; when `> 0`, enforced as a hard wall-clock deadline across all API rounds and in-flight `bash` commands, clamping remaining `timeout_seconds` and killing active commands on expiry).
  - `--max-rounds N` (int, default `0` = unlimited).
  - `--transcript-out PATH` (optional path to save final transcript JSON on exit, written even on timeout/error/interrupt so partial benchmark traces are preserved).
  - `--image PATH` (repeatable `action="append"`, validated on startup; fully encoded in Milestone 2).
- **Behavior by format:**
  - Never enters `vela_terminal.Terminal`, never starts `LiveSpinner`, never prompts interactively.
  - `text`: streams/prints assistant text only to `stdout`; writes tool commands (`$ ...`) and warnings/errors to `stderr` so `stdout` is cleanly pipeable.
  - `json`: suppresses stdout streaming during execution; writes a single JSON object to `stdout` at the end:
    ```json
    {
      "ok": true,
      "model": "provider:slug",
      "provider": "provider",
      "cwd": "/abs/path",
      "reply": "...",
      "elapsed_ms": 1234,
      "tokens": 15000,
      "input_tokens": 14000,
      "output_tokens": 1000,
      "cached_tokens": 11000,
      "cache_write_tokens": 0,
      "usd": 0.0123,
      "tool_rounds": 4,
      "tool_calls": 6,
      "finish_reason": "stop",
      "warning": "",
      "error": null,
      "transcript": []
    }
    ```
  - `stream-json`: emits one JSON object per line (NDJSON) to `stdout` for every event (`status`, `tool_start`, `tool_output`, `tool_end`, `delta`, `usage`), finishing with a final `{"type": "result", ...}` line containing the same summary fields as `json`.
- **Failure, `--max-rounds`, & exit-code contract (Builder call):**
  - **Exit codes:** `0` on normal completion (`ok: true`, including when `--max-rounds N` stops a turn with `finish_reason: "max_rounds"` and a clear `warning`, so benchmark harnesses still grade workspace changes), `1` on runtime/provider/timeout errors (`ok: false`), `130` on `KeyboardInterrupt` (`ok: false`).
  - **Partial telemetry preserved:** On timeout, error, or interrupt in headless mode, Vela still emits accumulated `tokens`, `input_tokens`, `output_tokens`, `cached_tokens`, `usd`, `tool_rounds`, `tool_calls`, and partial `transcript` in `json`/`stream-json`, and writes `--transcript-out` if specified.

---

## 6. Detailed Design — Milestone 2 (Full-Context Transcript, Live Streaming, Images)

### 6.1 Full-Context Editable `transcript.json`
- **Unified canonical message schema:**
  A transcript is a JSON list where each entry is one of:
  - Plain user/assistant message (existing format, 100% backwards-compatible):
    `{"role": "user"|"assistant", "content": "..."}`
  - Assistant message with tool calls:
    `{"role": "assistant", "content": "...", "tool_calls": [{"id": "...", "name": "bash", "arguments": {...}}], "thinking": [...]}` (`thinking` optional, preserved for Anthropic/Gemini signatures).
  - Tool result message:
    `{"role": "tool", "tool_call_id": "...", "name": "bash", "content": "..."}`
  - User message with optional attachments (Milestone 2.3):
    `{"role": "user", "content": "...", "images": [{"path": "...", "mime": "...", "data_b64": "..."}]}` (or lightweight path refs persisted cleanly in `transcript.json` without dumping megabytes of base64 into the file the model edits—store `{"path": "..."}` in `transcript.json` and encode base64 on send!).
- **Mid-turn sync & reload:**
  - `_stream_sse_api()` maintains a single `canonical_messages` list instead of splitting `base_messages` + `active_suffix`.
  - After executing each round's tool calls and appending the assistant `tool_calls` + `tool` result entries to `canonical_messages`, Vela checks whether the model modified `transcript.json` *during* that round:
    - If the file was modified by the model during a `bash` command: validate and reload it, then append the just-completed tool result(s) only if they aren't already represented, or—simpler and cleaner—**sync `transcript.json` BEFORE executing a round's bash calls** (so the model sees the full history up to the current call) **and check for edits immediately AFTER each bash call returns**; if the model edited `transcript.json`, adopt the edited list as the new history and still append the current tool call + output pair (or if the model's edit already pruned old tool outputs, preserve its edit intact), then sync `transcript.json` again before the next API request.
  - **Repair/normalization on reload:**
    - When building provider payloads (`_build_openai_messages`, `_build_anthropic_messages`, `_build_gemini_contents`), automatically sanitize any broken tool pairs caused by manual model pruning (e.g., drop orphaned `tool` results whose `tool_call_id` was removed, or convert dangling `tool_calls` without matching results into plain text notes) so a model's imperfect edit never triggers a 400 Bad Request from the API.
  - **Session persistence & commands:**
    - `self.messages` in `VelaSession` retains the canonical list (including tool entries) across turns unless pruned.
    - `/save` and `/resume` accept both legacy plain messages and canonical structured messages; `/history` and `/export` format tool calls and results cleanly.

### 6.2 Live `bash` Output Streaming
- Replace blocking `proc.communicate(timeout=timeout)` in `_run_bash_tool()` with a background reader thread reading chunks/lines from `proc.stdout` (merged `stderr=subprocess.STDOUT`) while the main thread enforces `timeout` via `proc.wait(timeout=...)`.
- Emit `{"type": "tool_output", "chunk": text}` events incrementally (throttled/batched cleanly so large outputs don't flood UI redraws) and `{"type": "tool_end", "exit_code": rc, "timed_out": timed_out, "elapsed_ms": ...}` on completion.
- Keep the exact same 30,000-char head+tail truncation for the string returned to the model, and keep `_kill_process_tree(proc)` on timeout or `KeyboardInterrupt`.
- Interactive terminal displays a compact live preview (last few lines or throttled stream under `↳ $ cmd`) without corrupting the spinner/TUI frame; `stream-json` emits `tool_output` / `tool_end` events directly.

### 6.3 Multimodal Image Attachments
- Stdlib-only loader (`_load_image_attachment(path)`): validates file exists, supported MIME type (`image/png`, `image/jpeg`, `image/webp`, `image/gif`), max size 20 MB, reads bytes and base64-encodes on demand.
- **Interactive UX:** `/attach <path>` stages an image for the next user message; `/attach` lists staged images; `/attach clear` clears them.
- **Headless UX:** `--image <path>` (repeatable) attaches image(s) to the prompt.
- **Provider encoding:**
  - OpenAI / OpenRouter / `openai_compat`: multimodal `content` array with `{"type": "text", "text": ...}` and `{"type": "image_url", "image_url": {"url": "data:<mime>;base64,<b64>"}}`.
  - Anthropic: `content` array with `{"type": "image", "source": {"type": "base64", "media_type": ..., "data": ...}}` + text block.
  - Gemini API: `parts` array with `{"inlineData": {"mimeType": ..., "data": ...}}` + text part.
  - OAuth CLIs (`chatgpt_oauth`, `google_oauth`): include `[attached image: <abs_path>]` in the user prompt text since the CLI agents have local filesystem access.

---

## 7. Left to the Builder
- Exact helper function decomposition inside `providers.py` and `vela.py`.
- Exact throttling interval / line preview cap for live `bash` output in `vela_terminal.py` (keep it readable and flicker-free).
- Exact unit test module organization under `tests/` (e.g., `tests/test_caching.py`, `tests/test_headless.py`, `tests/test_providers_compat.py`, `tests/test_transcript.py`, `tests/test_bash_streaming.py`, `tests/test_images.py`).
- Updating `README.md` and `DESIGN.md` to accurately reflect the new CLI flags, `openai_compat:`, caching behavior, full-context transcript, and `/attach`.
