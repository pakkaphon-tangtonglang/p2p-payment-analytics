"""Every report or source file the public docs point to exists: a claim must have its evidence."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", ROOT / "docs" / "memo.md", ROOT / "docs" / "decision-log.md"]
REFERENCE = re.compile(r"\b((?:reports|docs|src/p2p|sql)/[\w./-]+\.(?:md|py|sql))\b")


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_referenced_files_exist(doc: Path) -> None:
    text = doc.read_text(encoding="utf-8")
    missing = sorted({ref for ref in REFERENCE.findall(text) if not (ROOT / ref).exists()})
    assert missing == [], f"{doc.name} points to files that do not exist: {missing}"
