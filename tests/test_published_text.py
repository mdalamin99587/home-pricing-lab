"""House rule: no em dashes in any file of this project."""

from __future__ import annotations

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
FOLDERS = ["config", "docs", "src", "scripts", "tests"]
EM_DASH = "\u2014"


def test_no_em_dashes():
    files = list(PROJECT.glob("*.md")) + list(PROJECT.glob("*.toml"))
    for folder in FOLDERS:
        for pattern in ("*.py", "*.yaml", "*.md"):
            files += (PROJECT / folder).rglob(pattern)
    assert files
    bad = [str(f.relative_to(PROJECT)) for f in files if EM_DASH in f.read_text("utf-8")]
    assert bad == []
