import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from package_vela import build


class PackageTests(unittest.TestCase):
    def test_clean_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "Vela"
            build(dest)
            files = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
            self.assertEqual(
                files,
                {
                    "vela.py",
                    "vela_commands.py",
                    "vela_terminal.py",
                    "providers.py",
                    "vela.bat",
                    "README.md",
                    "DESIGN.md",
                    "assets/vela.svg",
                },
            )
            result = subprocess.check_output(
                [sys.executable, "-B", "-I", "vela.py", "--commands"], cwd=dest
            )
            self.assertIn(b"/models", result)
            self.assertNotIn(b"/mode ", result)
            self.assertNotIn(b"/persist ", result)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-I",
                    "-c",
                    "import sys; sys.path.insert(0, '.'); import vela, vela_terminal",
                ],
                cwd=dest,
                check=True,
            )
            (dest / ".env").write_text("private", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                build(dest)
