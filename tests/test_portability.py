"""Text files must be read and written as UTF-8 explicitly: Windows defaults to another
encoding, which breaks symbol lists and transcripts with non-ASCII characters."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "lighttts"


def test_every_text_read_and_write_names_its_encoding():
    offenders = []
    for path in SRC.rglob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\.(read_text|write_text)\(", line) and "encoding=" not in line:
                # a call may continue on the next line
                following = path.read_text(encoding="utf-8").splitlines()[n:n + 1]
                if not any("encoding=" in f for f in following):
                    offenders.append(f"{path.relative_to(SRC)}:{n}")
    assert not offenders, offenders


def test_no_source_file_is_ignored_by_git():
    """A broad .gitignore rule once hid src/lighttts/data and src/lighttts/models from git
    and from the built wheel."""
    import shutil
    import subprocess

    import pytest

    root = SRC.parents[1]
    if shutil.which("git") is None or not (root / ".git").exists():
        pytest.skip("not a git checkout")
    files = [str(p.relative_to(root)) for p in SRC.rglob("*.py")]
    # --no-index: also catch rules that match files already tracked (as the build tool does)
    proc = subprocess.run(["git", "check-ignore", "--no-index", *files], cwd=root,
                          capture_output=True, text=True)
    assert proc.returncode in (0, 1), proc.stderr  # 0: something ignored, 1: nothing ignored
    assert not proc.stdout.split(), proc.stdout
