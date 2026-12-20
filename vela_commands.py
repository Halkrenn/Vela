"""Local Vela commands. Only explicit prompts enter the model stream."""
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

import providers


# usage, description. The same table drives validation, search and help.
GROUPS = {
    "Models": {
        "models": ("[filter]", "Browse connected models"),
        "model": ("[provider:slug]", "Show or change model"),
        "favorite": ("name", "Bookmark the current model locally"),
        "favorites": ("", "List model shortcuts"),
        "use": ("name", "Switch to a favorite"),
        "login": ("[provider]", "Connect openrouter, openrouter-key, chatgpt or google"),
        "logout": ("[provider]", "Disconnect an account"),
    },
    "Workspace": {
        "persist": ("[on|off|status|task]", "Continue a task for up to six turns"),
        "cwd": ("[folder]", "Show or change folder"),
        "mode": ("[ro|edit]", "Select the requested tool permissions"),
        "plan": ("task", "Ask for a plan in read-only mode"),
        "review": ("focus", "Ask for a read-only review"),
        "diff": ("[staged]", "Inspect local Git changes without sending them"),
        "status": ("", "Refresh account and workspace details"),
        "doctor": ("", "Check local programs without contacting providers"),
    },
    "Conversation": {
        "context": ("", "Show chat size and tool access"),
        "usage": ("", "Show reported session tokens and quota"),
        "history": ("[count]", "Show recent turns, default 5"),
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
ALIASES = {"": "help", "?": "help", "clear": "new", "quit": "exit", "cd": "cwd",
           "permissions": "mode"}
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
        self.persist_enabled = False
        self.messages.clear()
        self.session_tokens = 0
        self.last_rate_limit_used_pct = None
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
            content = "\n\n".join(f"## {m['role']}\n\n{m['content']}" for m in self.messages)
            write_new(path, f"# {self.model}\n\n{content}\n")
        else:
            path = root / "sessions" / (name + ".json")
            if cmd == "resume":
                data = read_object(path)
                if data.get("model") != self.model or data.get("cwd") != str(self.cwd):
                    raise ValueError("Choose the original model and folder first. See /sessions.")
                messages = data.get("messages")
                if (not isinstance(messages, list) or len(messages) % 2 or
                        any(not isinstance(m, dict) or set(m) != {"role", "content"} or
                            m["role"] != ("assistant" if j % 2 else "user") or
                            not isinstance(m["content"], str) for j, m in enumerate(messages))):
                    raise ValueError("Invalid conversation.")
                self._reset_chat()
                self.messages = messages
                self.out_fn(f"Restored {len(messages)//2} turns. Mode unchanged.")
                return
            write_new(path, json.dumps(dict(model=self.model, cwd=str(self.cwd), messages=self.messages)))
        self.out_fn(f"Saved locally: {path}")

    def handle_line(self, raw_line):
        line = raw_line.strip()
        if not line:
            return True
        if not line.startswith("/") or line.startswith("//"):
            return self._chat(line[1:] if line.startswith("//") else line, persist=self.persist_enabled)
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
        elif cmd == "persist":
            control = arg.lower()
            if control in ("on", "off"):
                self.persist_enabled = control == "on"
            elif control not in ("", "status"):
                self._chat(arg, persist=True)
                return
            state = "on" if self.persist_enabled else "off"
            self.out_fn(f"Persistence {state} for this chat. /persist <task> runs one task. "
                        "Up to six model calls per task. Ctrl+C stops the run. Each call may incur charges.")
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
                        self._chat(text, persist=self.persist_enabled)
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
                    if self.sandbox != "read-only":
                        self.sandbox = "read-only"
                        self.out_fn("New workspace opened read-only. Use /mode edit to allow changes here.")
            self.out_fn(f"Workspace: {self.cwd}")
        elif cmd == "mode":
            if arg:
                modes = {"ro":"read-only", "read-only":"read-only", "edit":"workspace-write",
                         "write":"workspace-write", "workspace-write":"workspace-write"}
                if arg.lower() not in modes:
                    raise ValueError("Usage: /mode ro|edit")
                self.sandbox = modes[arg.lower()]
                if self.codex_session:
                    self.codex_session.set_context(sandbox=self.sandbox)
            self.out_fn(f"Mode: {self.sandbox} | Workspace: {self.cwd}")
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
            for key, finder in (("codex", providers.find_codex_bin), ("agy", providers.find_agy_bin)):
                self.out_fn(f"{key}: {finder() or 'not found'}")
        elif cmd == "context":
            size = sum(len(m["content"]) for m in self.messages)
            tools = self.sandbox if self.model.startswith(("chatgpt_oauth:", "google_oauth:")) else "text only"
            self.out_fn(f"{len(self.messages)//2} turns | {size:,} characters | Tools: {tools}")
            self.out_fn(f"{self.model or '(none)'} | {self.cwd}")
        elif cmd == "usage":
            self.out_fn(f"Reported tokens: {self.session_tokens:,}")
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
                for m in self.messages[-2*count:]:
                    self.out_fn(f"{m['role']}> {m['content']}")
                return
            if self.codex_session:
                self.codex_session.reset_thread()
            if cmd == "retry":
                previous = self.messages[-2:]
                del self.messages[-2:]
                length = len(self.messages)
                try:
                    self._chat(previous[0]["content"])
                finally:
                    if len(self.messages) == length:
                        self.messages.extend(previous)
                return
            if cmd == "undo":
                del self.messages[-2:]
            else:
                self.messages = self.messages[-2*count:]
            self.out_fn(f"{len(self.messages)//2} turns kept. Files unchanged.")
