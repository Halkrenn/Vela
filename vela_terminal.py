"""Vela's interactive terminal. Redirected streams keep the plain CLI."""

import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from collections import deque
from contextlib import closing

import providers
from vela_commands import ALIASES, COMMANDS

ESC = "\033["
RESET = ESC + "0m"
BLUE = ESC + "38;2;99;155;255m"
IVORY = ESC + "38;2;250;246;233m"
GOLD = ESC + "38;2;246;188;99m"
DIM = ESC + "38;2;145;169;197m"
PANEL = ESC + "48;2;17;34;55m"
SELECT = ESC + "48;2;36;71;119m"
PLAIN = re.compile(r"\033\[[0-9;]*m")


def clean(text):
    return "".join(c for c in text.expandtabs(4) if c.isprintable() or c == "\n")


def cells(text):
    if text.isascii():
        return len(text)
    return sum(
        0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1
        for c in text
    )


def fit(text, width):
    text = text[: max(0, width)]
    while cells(text) > width and text:
        text = text[:-1]
    return text


def banner(width, height):
    if width < 20 or height < 12:
        return [GOLD + " ✦ " + IVORY + "Vela" if width >= 7 else IVORY + "Vela"[:width]]
    return [
        BLUE + "    ◢" + IVORY + " ◣ " + GOLD + "✦",
        BLUE + "   ◢█" + IVORY + " █◣   " + ESC + "1mVela" + RESET,
        BLUE + "  ◥▀▀▀▀▀◤",
    ]


def account_text(pid, data):
    data = data or {}
    if pid == "openrouter" and data.get("remaining_usd") is not None:
        return f"OpenRouter  ${data['remaining_usd']:,.2f} left"
    names = {
        "openrouter": "OpenRouter",
        "chatgpt_oauth": "Codex",
        "google_oauth": "Gemini",
        "anthropic_api": "Anthropic",
        "openai_api": "OpenAI",
        "gemini_api": "Gemini API",
    }
    limits = [
        f"{b['name']}  {b['remaining_pct']:g}% left"
        for b in data.get("buckets", [])
        if b.get("remaining_pct") is not None
    ]
    return names.get(pid, pid) + "  " + ("  ·  ".join(limits) or "usage unavailable")


class Footer:
    def __init__(self, session):
        self.s = session
        self.source = self.data = self.worker = self.statuses = None
        self.next_check = 0

    def refresh(self):
        s = self.s
        pid = s.model.partition(":")[0]
        if self.source != pid or self.statuses is not s.statuses:
            self.source, self.statuses = pid, s.statuses
            self.data = self.worker = None
            self.last_used = None
            self.next_check = 0
        if not pid or not any(st["id"] == pid and st.get("authenticated") for st in s.statuses):
            return
        if s.last_rate_limit_used_pct != self.last_used:
            self.last_used = s.last_rate_limit_used_pct
            if self.last_used is not None:
                self.next_check = 0
                self.data = None
        if time.monotonic() < self.next_check or (self.worker and self.worker.is_alive()):
            return
        fetch = {
            "chatgpt_oauth": providers._fetch_chatgpt_oauth_usage,
            "google_oauth": providers._fetch_google_oauth_usage,
            "openrouter": lambda: providers._fetch_openrouter_usage(s.env_path),
        }.get(pid)
        if not fetch:
            return

        def load():
            try:
                result = fetch()
            except (OSError, ValueError, RuntimeError, TypeError):
                result = None
            if self.worker is threading.current_thread():
                self.data = result

        self.next_check = time.monotonic() + providers.QUOTA_TTL_SECONDS
        self.worker = threading.Thread(target=load, daemon=True)
        self.worker.start()

    def text(self):
        s = self.s
        pid, _, slug = s.model.partition(":")
        if not pid:
            return "/login to connect"
        if not any(st["id"] == pid and st.get("authenticated") for st in s.statuses):
            return "/login to connect  ·  " + slug
        data = self.data if pid == self.source else None
        if (
            not (data or {}).get("buckets")
            and pid == "chatgpt_oauth"
            and s.last_rate_limit_used_pct is not None
        ):
            label = f"Codex  {max(0, 100 - s.last_rate_limit_used_pct)}% left (last report)"
        else:
            label = account_text(pid, data)
            if not data and self.worker and self.worker.is_alive():
                label = label.replace("usage unavailable", "checking usage…")
        mode = "  ·  " + s.sandbox if pid.endswith("_oauth") else ""
        tokens = f"  ·  {s.session_tokens:,} tokens" if s.session_tokens else ""
        return label + ("  ·  persist" if s.persist_enabled else "") + mode + "  ·  " + slug + tokens


class Editor:
    def __init__(self, commands=True):
        self.commands = commands
        self.text = ""
        self.pos = self.selected = 0
        self.moved = self.dismissed = False

    @property
    def matches(self):
        if not self.commands or self.dismissed or not self.text.startswith("/"):
            return []
        prefix = self.text[1:].lower()
        options = [name for name in COMMANDS if name.startswith(prefix)]
        if prefix in options:
            options.remove(prefix)
            options.insert(0, prefix)
        return options

    def key(self, k):
        options = self.matches
        if options and k in ("up", "down"):
            self.selected = (self.selected + (1 if k == "down" else -1)) % len(options)
            self.moved = True
            return
        if k == "escape":
            self.dismissed = True
            return
        if k in ("tab", "enter"):
            typed = self.text[1:].lower()
            if options and (
                self.moved or k == "tab" or (typed not in ALIASES and typed not in COMMANDS)
            ):
                name = options[self.selected]
                usage = COMMANDS[name][0]
                self.text = "/" + name
                if k == "tab" or (usage and not usage.startswith("[")):
                    self.text += " "
                    self.pos = len(self.text)
                    return
            return self.text if k == "enter" else None
        if k == "left":
            self.pos = max(0, self.pos - 1)
        elif k == "right":
            self.pos = min(len(self.text), self.pos + 1)
        elif k == "home":
            self.pos = 0
        elif k == "end":
            self.pos = len(self.text)
        elif k == "backspace" and self.pos:
            self.pos -= 1
            self.text = self.text[: self.pos] + self.text[self.pos + 1 :]
        elif k == "delete":
            self.text = self.text[: self.pos] + self.text[self.pos + 1 :]
        elif (len(k) == 1 and k.isprintable()) or k.startswith("paste:"):
            value = k if len(k) == 1 else k[6:]
            self.text = self.text[: self.pos] + value + self.text[self.pos :]
            self.pos += len(value)
        else:
            return
        self.selected = 0
        self.moved = self.dismissed = False


CONTROL = {
    "\r": "enter",
    "\n": "enter",
    "\t": "tab",
    "\b": "backspace",
    "\x7f": "backspace",
    "\033": "escape",
    "\x01": "home",
    "\x05": "end",
}


def keys():
    if os.name == "nt":
        import msvcrt

        special = dict(
            zip("HPKMGOSIQ", ("up", "down", "left", "right", "home", "end", "delete", "pgup", "pgdn"))
        )
        while True:
            if not msvcrt.kbhit():
                time.sleep(0.025)
                yield None
                continue
            char = msvcrt.getwch()
            if char in ("\x00", "\xe0"):
                yield special.get(msvcrt.getwch())
                continue
            if 0xD800 <= ord(char) <= 0xDBFF:
                char = (
                    (char + msvcrt.getwch())
                    .encode("utf-16", "surrogatepass")
                    .decode("utf-16", "replace")
                )
            if char in ("\x1a", "\x04"):
                raise EOFError
            if char == "\x03":
                raise KeyboardInterrupt
            yield CONTROL.get(char, char)
    else:
        import select
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        arrows = {
            "[A": "up",
            "[B": "down",
            "[C": "right",
            "[D": "left",
            "[H": "home",
            "[F": "end",
            "[1~": "home",
            "[4~": "end",
            "[3~": "delete",
            "[5~": "pgup",
            "[6~": "pgdn",
        }
        try:
            tty.setcbreak(fd)
            sys.stdout.write(ESC + "?2004h")
            sys.stdout.flush()
            with open(fd, "rb", buffering=0, closefd=False) as stream:
                import codecs

                read = codecs.getreader("utf-8")(stream, errors="replace").read
                while True:
                    if not select.select([fd], [], [], 0.1)[0]:
                        yield None
                        continue
                    char = read(1)
                    if char in ("", "\x04"):
                        raise EOFError
                    if char != "\033":
                        yield CONTROL.get(char, char)
                        continue
                    seq = ""
                    while len(seq) < 10 and select.select([fd], [], [], 0.04)[0]:
                        seq += read(1)
                        if len(seq) > 1 and (seq[-1].isalpha() or seq.endswith("~")):
                            break
                    if seq == "[200~":
                        buf = deque(maxlen=6)
                        pasted = []
                        while "".join(buf) != "\033[201~":
                            c = read(1)
                            if not c:
                                raise EOFError
                            pasted.append(c)
                            buf.append(c)
                        yield "paste:" + clean("".join(pasted[:-6]).replace("\r", "\n"))
                    else:
                        yield arrows.get(seq, "escape")
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            sys.stdout.write(ESC + "?2004l")
            sys.stdout.flush()


def menu(editor, width, room):
    matches = editor.matches
    if not matches or room < 3 or width < 12:
        return []
    count = min(6, room - 2, len(matches))
    start = max(0, editor.selected - count + 1)
    hint = fit(f" ↑↓  Enter  Tab  Esc   {editor.selected + 1}/{len(matches)} ", width - 2)
    rows = [BLUE + "╭" + "─" * (width - 2) + "╮"]
    for i in range(start, start + count):
        name = matches[i]
        desc = COMMANDS[name][1]
        item = fit((" › " if i == editor.selected else "   ") + f"/{name:<11} {desc}", width - 2)
        rows.append(
            BLUE
            + "│"
            + (SELECT + IVORY if i == editor.selected else PANEL + DIM)
            + item
            + " " * (width - 2 - cells(item))
            + RESET
            + BLUE
            + "│"
        )
    rows.append(BLUE + "╰" + DIM + hint + BLUE + "─" * (width - 2 - cells(hint)) + "╯")
    return rows


class Terminal:
    encoding = "utf-8"

    def __init__(self, session):
        self.s = session
        self.footer = Footer(session)
        self.lines = deque([""], maxlen=3000)
        self.editor = None
        self.prompt = "› "
        self.secret = False
        self.scroll = 0
        self.previous = []
        self.history = deque(maxlen=100)
        self.last_draw = 0
        self.busy = ""
        self.lock = threading.RLock()

    def frame(self, width, height):
        top = banner(width, height) if height >= 4 else []
        popup = menu(self.editor, width, height - len(top) - 3) if self.editor else []
        space = max(0, height - len(top) - len(popup) - 2)
        body = []
        for line in reversed(self.lines):
            if len(body) >= space + self.scroll:
                break
            if line:
                parts = []
                while line:
                    piece = fit(line, width) or " "
                    parts.append(piece)
                    line = line[len(piece) :]
                body.extend(reversed(parts))
            elif body:
                body.append("")
        self.scroll = min(self.scroll, max(0, len(body) - space))
        body = list(reversed(body[self.scroll : self.scroll + space]))
        rows = top + [""] * (space - len(body)) + body + popup
        cursor = 1
        if self.editor:
            e = self.editor
            prefix = fit(self.prompt, max(0, width - 2))
            room = width - cells(prefix) - 1
            text = "•" * len(e.text) if self.secret else e.text.replace("\n", "↵")
            left = fit(text[: e.pos][::-1], room)[::-1]
            cursor += cells(prefix + left)
            rows.append(GOLD + prefix + IVORY + left + fit(text[e.pos :], room - cells(left)))
        else:
            rows.append(DIM + fit(self.busy, width))
        label = fit(" " + clean(self.footer.text()).replace("\n", " "), width)
        rows.append(PANEL + IVORY + label + " " * (width - cells(label)))
        return rows, cursor

    def draw(self, force=False):
        with self.lock:
            now = time.monotonic()
            if not force and now - self.last_draw < 0.03:
                return
            self.last_draw = now
            w, h = shutil.get_terminal_size()
            if w < 3 or h < 2:
                return
            rows, col = self.frame(w - 1, h)
            out = [ESC + "?25l"]
            for i, line in enumerate(rows):
                if len(self.previous) != h or self.previous[i] != line:
                    out.append(f"{ESC}{i + 1};1H{ESC}2K{line}{RESET}")
            if len(out) == 1 and not force:
                return
            if self.editor:
                out.append(f"{ESC}{h - 1};{col}H{ESC}?25h")
            sys.stdout.write("".join(out))
            sys.stdout.flush()
            self.previous = rows

    def write(self, chunk):
        with self.lock:
            if chunk.startswith("\r\033[2K"):
                self.busy = clean(chunk[5:])
            else:
                pieces = clean(chunk).split("\n")
                self.lines[-1] += pieces[0]
                self.lines.extend(pieces[1:])
            self.draw()

    def flush(self):
        pass

    def isatty(self):
        return True

    def output(self, msg=""):
        self.write(str(msg) + "\n")
        self.draw(True)

    def read(self, prompt="› ", *, secret=False, commands=False):
        self.prompt, self.secret = prompt, secret
        self.editor = e = Editor(commands)
        history_index = len(self.history)
        draft = ""
        self.draw(True)
        try:
            with closing(keys()) as events:
                for key in events:
                    if key is None:
                        if commands:
                            self.footer.refresh()
                        self.draw()
                        continue
                    if key in ("pgup", "pgdn"):
                        page = max(1, shutil.get_terminal_size().lines - 10)
                        self.scroll = max(0, self.scroll + (page if key == "pgup" else -page))
                    elif commands and key in ("up", "down") and not e.matches:
                        if history_index == len(self.history):
                            draft = e.text
                        history_index = max(
                            0, min(len(self.history), history_index + (1 if key == "down" else -1))
                        )
                        e.text = (
                            draft if history_index == len(self.history) else self.history[history_index]
                        )
                        e.pos = len(e.text)
                        e.selected = 0
                        e.moved = e.dismissed = False
                    else:
                        self.scroll = 0
                        result = e.key(key)
                        if result is not None:
                            if not secret:
                                if commands and result:
                                    self.history.append(result)
                                self.write(prompt + result + "\n")
                            return result
                    self.draw(True)
            raise EOFError
        finally:
            self.editor = None
            self.draw(True)

    def run(self):
        s = self.s
        s.input_fn, s.out_fn, s.delta_fn = self.read, self.output, self.write
        s.secret_fn = lambda prompt: self.read(prompt, secret=True)
        s.spinner_stream = self
        sys.stdout.write(ESC + "?1049h" + ESC + "2J")
        try:
            while True:
                self.footer.refresh()
                line = self.read(commands=True)
                if not s.handle_line(line):
                    break
                cmd = line.strip().split(" ", 1)[0].lower()
                if cmd == "/login":
                    self.previous = []
                if cmd in ("/usage", "/status"):
                    self.footer.next_check = 0
        except (EOFError, KeyboardInterrupt):
            pass
        finally:
            sys.stdout.write(RESET + ESC + "?25h" + ESC + "?1049l")
            sys.stdout.flush()
