"""Build the same clean Vela folder for local testing and GitHub downloads."""

import argparse
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parent
FILES = (
    "vela.py",
    "vela_commands.py",
    "vela_terminal.py",
    "providers.py",
    "vela.bat",
    "README.md",
    "DESIGN.md",
    "assets/vela.svg",
)


def build(dest: Path) -> None:
    # A new folder cannot contain a developer's credentials or stale modules.
    dest.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New folder to create")
    build(parser.parse_args().destination)
