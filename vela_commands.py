"""Local Vela commands. Only explicit prompts enter the model stream."""
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

import providers


_TURN_PREFIX_RE = re.compile(r"^(?:\[(?:session|runtime): [^\n]*\]\n\n)+")


def strip_turn_prefixes(text: str) -> str:
    """Strip leading persisted [session: ...] and/or [runtime: ...] turn prefixes."""
    return _TURN_PREFIX_RE.sub("", text)


def message_text_size(messages) -> int:
    """Sum character length of message contents and serialized tool_calls arguments."""
    total = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        total += len(str(m.get("content") or ""))
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                args = tc.get("arguments")
                if isinstance(args, str):
                    total += len(args)
                elif args is not None:
                    try:
                        total += len(json.dumps(args, ensure_ascii=False))
                    except (TypeError, ValueError):
                        total += len(str(args))
    return total


def count_user_turns(messages) -> int:
    """Count logical user turns in a canonical message list."""
    return sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "user")


def _slice_last_turns(messages, count: int):
    """Return all messages belonging to the newest `count` logical user turns."""
    starts = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"]
    if not starts:
        return list(messages[-count:])
    if len(starts) <= count:
        return list(messages)
    return list(messages[starts[-count]:])


def _format_export_markdown(messages) -> str:
    sections = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        if role == "tool":
            tname = str(m.get("name") or "bash")
            tcid = str(m.get("tool_call_id") or "")
            header = f"## tool ({tname})" + (f" `{tcid}`" if tcid else "")
            sections.append(f"{header}\n\n```\n{content}\n```")
        elif role == "assistant" and m.get("tool_calls"):
            parts = []
            if content.strip():
                parts.append(content)
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                tc_name = str(tc.get("name") or "tool")
                tc_args = tc.get("arguments")
                args_text = tc_args if isinstance(tc_args, str) else json.dumps(tc_args, ensure_ascii=False, indent=2)
                parts.append(f"### Tool Call: `{tc_name}`\n\n```json\n{args_text}\n```")
            sections.append("## assistant\n\n" + "\n\n".join(parts))
        else:
            img_notes = [
                f"[attached image: {img['path']}]"
                for img in (m.get("images") or [])
                if isinstance(img, dict) and isinstance(img.get("path"), str) and img["path"].strip()
            ] if role == "user" else []
            body = "\n".join([p for p in (content, *img_notes) if p]) if img_notes else content
            sections.append(f"## {role}\n\n{body}")
    return "\n\n".join(sections)


def _format_history_lines(messages) -> list[str]:
    lines = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        if role == "tool":
            tname = str(m.get("name") or "bash")
            one_line = " ".join(content.strip().splitlines())
            if len(one_line) > 200:
                one_line = one_line[:197] + "..."
            lines.append(f"tool ({tname})> {one_line}")
        elif role == "assistant" and m.get("tool_calls"):
            if content.strip():
                lines.append(f"assistant> {content}")
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                tc_name = str(tc.get("name") or "tool")
                tc_args = tc.get("arguments")
                if isinstance(tc_args, dict) and tc_name == "bash" and isinstance(tc_args.get("command"), str):
                    arg_summary = tc_args["command"]
                elif isinstance(tc_args, str):
                    arg_summary = tc_args
                else:
                    arg_summary = json.dumps(tc_args, ensure_ascii=False)
                if len(arg_summary) > 160:
                    arg_summary = arg_summary[:157] + "..."
                lines.append(f"assistant ({tc_name})> {arg_summary}")
        else:
            img_notes = [
                f"[attached image: {img['path']}]"
                for img in (m.get("images") or [])
                if isinstance(img, dict) and isinstance(img.get("path"), str) and img["path"].strip()
            ] if role == "user" else []
            body = "\n".join([p for p in (content, *img_notes) if p]) if img_notes else content
            lines.append(f"{role}> {body}")
    return lines


# usage, description. The same table drives validation, search and help.
GROUPS = {
    "Models": {
        "models": ("[filter]", "Browse connected models"),
        "model": ("[provider:slug]", "Show or change model"),
        "favorite": ("name", "Bookmark the current model locally"),
        "favorites": ("", "List model shortcuts"),
        "use": ("name", "Switch to a favorite"),
        "login": ("[provider]", "Connect openrouter, openrouter-key, chatgpt, google or compat"),
        "logout": ("[provider]", "Disconnect an account"),
    },
    "Workspace": {
        "cwd": ("[folder]", "Show or change folder"),
        "plan": ("task", "Ask for a plan before editing"),
        "review": ("focus", "Ask for a code review"),
        "diff": ("[staged]", "Inspect local Git changes without sending them"),
        "status": ("", "Refresh account and workspace details"),
        "doctor": ("", "Check local programs without contacting providers"),
    },
    "Conversation": {
        "context": ("", "Show chat size and tool access"),
        "usage": ("", "Show reported session tokens, cost and quota"),
        "history": ("[count]", "Show recent turns, default 5"),
        "attach": ("[path|clear]", "Attach an image to the next prompt"),
        "paste": ("", "Compose multiple lines until /send or /cancel"),
        "retry": ("", "Resend the last prompt and replace its reply"),
        "undo": ("", "Drop the last exchange from chat only"),
        "trim": ("count", "Keep the newest exchanges"),
        "new": ("", "Clear chat and counters"),
        "save": ("name", "Save a new plain-text snapshot"),
        "sessions": ("", "List saved snapshots"),
        "resume": ("name", "Restore a snapshot in this folder and model"),
        "export": ("name", "Write the chat to a new Markdown file"),
        "help": ("[search]", "Find commands by name or description"),
        "exit": ("", "End the session"),
    },
}
COMMANDS = {key: value for group in GROUPS.values() for key, value in group.items()}
ALIASES = {"": "help", "?": "help", "clear": "new", "quit": "exit", "cd": "cwd"}
PREFIXES = {
    "plan": "Plan only. Do not change files. Explain steps, risks and verification for: ",
    "review": "Review only. Do not change files. Report concrete issues with evidence and tests for: ",
}


def read_object(path):
    if path.stat().st_size > 16_000_000:
        raise ValueError("Saved file exceeds 16 MB.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Invalid saved file.")
    return value


def write_new(path, body):
    if len(body.encode("utf-8")) > 16_000_000:
        raise ValueError("Snapshot exceeds 16 MB. Use /trim first.")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(body)


class Commands:
    @staticmethod
    def print_commands(output=print, query=""):
        found = False
        for title, group in GROUPS.items():
            rows = []
            for key, (args, desc) in group.items():
                usage = f"/{key} {args}".strip()
                if query.lower() in f"{title} {usage} {desc}".lower():
                    rows.append(f"  {usage:25} {desc}")
            if rows:
                output(title + "\n" + "\n".join(rows))
                found = True
        if not found:
            output("No match. Type / to list commands.")
        elif not query:
            output("Aliases: /clear = /new, /cd = /cwd, /quit = /exit. Use // for a literal slash.")

    def _reset_chat(self):
        self.messages.clear()
        if hasattr(self, "pending_images"):
            self.pending_images.clear()
        self.turn_count = 0
        self.session_tokens = 0
        self.session_cached_tokens = 0
        self.session_usd = 0.0
        self.last_turn_stats = None
        self.last_rate_limit_used_pct = None
        self._remove_transcript()
        if self.codex_session:
            self.codex_session.reset_thread()

    def _switch_context(self):
        if self.messages:
            self.out_fn("Started a fresh chat for the new folder or model. Use /save before switching to keep a copy.")
        self.close()
        self._reset_chat()

    def _storage(self, cmd, name):
        root = self.data_dir
        if cmd in ("favorites", "sessions"):
            folder = root / cmd
            files = sorted(folder.glob("*.json"))
            if not files:
                self.out_fn(f"No saved {cmd}.")
            for path in files:
                try:
                    data = read_object(path)
                    self.out_fn(f"{path.stem}  {data['model']}  {data.get('cwd','')}".rstrip())
                except (KeyError, ValueError, OSError):
                    self.out_fn(f"{path.stem}  (unreadable)")
            return
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or re.fullmatch(
                r"con|prn|aux|nul|com[0-9]|lpt[0-9]", name, re.I):
            raise ValueError("Use 1–64 letters, digits, underscores or hyphens for a name.")
        if cmd in ("favorite", "use"):
            path = root / "favorites" / (name + ".json")
            if cmd == "use":
                spec = read_object(path).get("model")
                if not isinstance(spec, str) or not spec.strip():
                    raise ValueError("Invalid favorite.")
                self._set_model(spec)
                self.out_fn(f"Active model: {self.model}")
                return
            if not self.model:
                raise ValueError("Choose a model first.")
            write_new(path, json.dumps({"model": self.model}))
        elif cmd == "export":
            path = root / "exports" / (name + ".md")
            content = _format_export_markdown(self.messages)
            write_new(path, f"# {self.model}\n\n{content}\n")
        else:
            path = root / "sessions" / (name + ".json")
            if cmd == "resume":
                data = read_object(path)
                if data.get("model") != self.model or data.get("cwd") != str(self.cwd):
                    raise ValueError("Choose the original model and folder first. See /sessions.")
                messages = data.get("messages")
                if not isinstance(messages, list):
                    raise ValueError("Invalid conversation.")
                if messages:
                    is_legacy_plain = all(
                        isinstance(m, dict)
                        and set(m) == {"role", "content"}
                        and m["role"] in ("user", "assistant")
                        and isinstance(m["content"], str)
                        for m in messages
                    )
                    if not is_legacy_plain:
                        parsed = providers.parse_valid_transcript(json.dumps(messages, ensure_ascii=False))
                        if parsed is None:
                            raise ValueError("Invalid conversation.")
                        messages = parsed
                self._reset_chat()
                self.messages = messages
                if self.messages:
                    self._sync_transcript()
                turns = count_user_turns(self.messages)
                count_label = f"{turns} turns" if turns else f"{len(self.messages)} messages"
                self.out_fn(f"Restored {count_label}.")
                return
            write_new(path, json.dumps(dict(model=self.model, cwd=str(self.cwd), messages=self.messages)))
        self.out_fn(f"Saved locally: {path}")

    def handle_line(self, raw_line):
        line = raw_line.strip()
        if not line:
            return True
        if not line.startswith("/") or line.startswith("//"):
            return self._chat(line[1:] if line.startswith("//") else line)
        parts = line[1:].split(maxsplit=1)
        cmd = parts[0].lower() if parts else ""
        arg = parts[1] if len(parts) > 1 else ""
        cmd = ALIASES.get(cmd, cmd)
        if cmd not in COMMANDS:
            match = difflib.get_close_matches(cmd, COMMANDS, n=1)
            hint = f"Did you mean /{match[0]}?" if match else "Type / for help."
            self.out_fn(f"Unknown command. {hint}")
            return True
        usage = COMMANDS[cmd][0]
        if (arg and not usage) or (not arg and usage and not usage.startswith("[")):
            self.out_fn(f"Usage: /{cmd} {usage}".rstrip())
            return True
        if cmd == "exit":
            self.close()
            self.out_fn("Exiting.")
            return False
        try:
            self._command(cmd, arg)
        except FileExistsError:
            self.out_fn("Name already used. Choose another to keep both copies.")
        except (ValueError, OSError, RuntimeError, RecursionError) as exc:
            self.out_fn(f"[error] {exc}")
        except (KeyboardInterrupt, EOFError):
            self.out_fn("Cancelled.")
        return True

    def _command(self, cmd, arg):
        if cmd == "help":
            self.print_commands(self.out_fn, arg)
        elif cmd == "attach":
            sub = arg.strip()
            if not sub:
                if not self.pending_images:
                    self.out_fn("No images attached.")
                else:
                    for idx, img in enumerate(self.pending_images, start=1):
                        self.out_fn(f"  {idx}) {img['path']} ({img['mime']})")
            elif sub.lower() == "clear":
                self.pending_images.clear()
                self.out_fn("Cleared attached images.")
            else:
                info = providers.validate_image_path(sub.strip('"').strip("'"), cwd=self.cwd)
                self.pending_images.append(info)
                self.out_fn(f"Attached image: {info['path']} ({len(self.pending_images)} pending)")
        elif cmd == "paste":
            self.out_fn("Enter text. Put /send or /cancel on its own line.")
            lines = []
            while True:
                line = self.input_fn("... ")
                if line == "/cancel":
                    return
                if line == "/send":
                    text = "\n".join(lines)
                    if text.strip():
                        self._chat(text)
                    return
                lines.append(line)
        elif cmd == "diff":
            if arg not in ("", "staged"):
                raise ValueError("Usage: /diff [staged]")
            args = ["git", "--no-pager", "diff", "--no-ext-diff", "--no-textconv", "--no-color"]
            if arg:
                args.append("--cached")
            try:
                result = subprocess.run(args + ["--", "."], cwd=self.cwd, timeout=12,
                                        capture_output=True, text=True, encoding="utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                raise ValueError("Git timed out.") from None
            text = result.stderr if result.returncode else result.stdout
            self.out_fn((text[:20000] or "No tracked changes.") +
                        ("\n[output truncated]" if len(text) > 20000 else ""))
        elif cmd in ("save", "sessions", "resume", "export", "favorite", "favorites", "use"):
            self._storage(cmd, arg)
        elif cmd == "new":
            self._reset_chat()
            self.out_fn("Context cleared.")
        elif cmd == "cwd":
            if arg:
                target = (self.cwd / Path(arg.strip('"')).expanduser()).resolve()
                if not target.is_dir():
                    raise ValueError(f"Directory not found: {target}")
                if target != self.cwd:
                    self._switch_context()
                    self.cwd = target
            self.out_fn(f"Workspace: {self.cwd}")
        elif cmd == "model":
            if arg:
                self._set_model(arg)
            self.out_fn(f"Active model: {self.model or '(none)'}")
        elif cmd == "models":
            self._handle_models(arg)
        elif cmd == "login":
            self._handle_login(arg)
        elif cmd == "logout":
            self._handle_logout(arg)
        elif cmd == "status":
            self._print_status()
        elif cmd == "doctor":
            self.out_fn(f"Python {sys.version.split()[0]} | Local data: {self.data_dir}")
            fallback = "powershell.exe" if providers._is_windows() else "/bin/sh"
            self.out_fn(f"bash: {providers.find_bash_bin() or f'not found (fallback: {fallback})'}")
            for key, finder in (("codex", providers.find_codex_bin), ("agy", providers.find_agy_bin)):
                self.out_fn(f"{key}: {finder() or 'not found'}")
        elif cmd == "context":
            size = message_text_size(self.messages)
            self.out_fn(f"{count_user_turns(self.messages)} turns | {size:,} characters | Tools: bash (yolo)")
            self.out_fn(f"{self.model or '(none)'} | {self.cwd}")
        elif cmd == "usage":
            cost = f" | ${self.session_usd:.4f}" if self.session_usd else ""
            cached = f" ({self.session_cached_tokens:,} cached)" if getattr(self, "session_cached_tokens", 0) else ""
            self.out_fn(f"Reported tokens: {self.session_tokens:,}{cached}{cost}")
            if self.last_rate_limit_used_pct is not None:
                self.out_fn(f"Last reported quota used: {self.last_rate_limit_used_pct}%")
        elif cmd in PREFIXES:
            self._chat(PREFIXES[cmd] + arg)
        elif cmd in ("history", "trim", "undo", "retry"):
            if not self.messages:
                self.out_fn("No conversation yet.")
                return
            count = int(arg or "5")
            if count < 1:
                raise ValueError("Use a positive turn count.")
            if cmd == "history":
                for line in _format_history_lines(_slice_last_turns(self.messages, count)):
                    self.out_fn(line)
                return
            if self.codex_session:
                self.codex_session.reset_thread()
            if cmd == "retry":
                last_user = next(
                    (i for i in range(len(self.messages) - 1, -1, -1) if self.messages[i].get("role") == "user"),
                    None,
                )
                if last_user is None:
                    self.out_fn("No user prompt to retry.")
                    return
                previous = self.messages[last_user:]
                del self.messages[last_user:]
                length = len(self.messages)
                prev_images = previous[0].get("images")
                prior_pending = list(self.pending_images)
                staged_retry_images = False
                if isinstance(prev_images, list) and prev_images and not self.pending_images:
                    self.pending_images = [dict(img) for img in prev_images if isinstance(img, dict)]
                    staged_retry_images = bool(self.pending_images)
                try:
                    self._chat(strip_turn_prefixes(previous[0]["content"]))
                finally:
                    if len(self.messages) == length:
                        self.messages.extend(previous)
                        if staged_retry_images:
                            self.pending_images = prior_pending
                        if self.messages:
                            self._sync_transcript()
                return
            if cmd == "undo":
                last_user = next(
                    (i for i in range(len(self.messages) - 1, -1, -1) if self.messages[i].get("role") == "user"),
                    None,
                )
                if last_user is not None:
                    del self.messages[last_user:]
                else:
                    self.messages.clear()
            else:
                self.messages = _slice_last_turns(self.messages, count)
            if self.messages:
                self._sync_transcript()
            else:
                self._remove_transcript()
            self.out_fn(f"{count_user_turns(self.messages)} turns kept. Files unchanged.")
