"""Dataset preparation and loading."""

import json
from pathlib import Path


def read_manifest(path: str | Path) -> list[dict]:
    """A JSON-lines manifest: one object per line; blank lines are skipped."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def read_id_list(path: str | Path) -> frozenset[str]:
    """One clip ID per line. Text after "#" and blank lines are ignored."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    kept = (line.split("#", 1)[0].strip() for line in lines)
    return frozenset(line.split()[0] for line in kept if line)
