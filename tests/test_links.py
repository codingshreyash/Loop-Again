"""Every relative markdown link in README.md, results/README.md, docs/**/*.md, research/**/*.md and report/*.md
points at an existing path.

Checks inline links [text](target) and reference definitions [id]: target. External links
(scheme://, mailto:), pure anchors (#...) and links inside fenced code blocks or inline code are ignored.
The #fragment and any ?query are stripped; the file itself must exist (anchors are not checked).
"""
import re
from urllib.parse import unquote

import pytest

from conftest import REPO

MD_FILES = sorted({REPO / "README.md", REPO / "results" / "README.md", *(REPO / "docs").rglob("*.md"),
                   *(REPO / "research").rglob("*.md"), *(REPO / "report").glob("*.md")})
MD_FILES = [p for p in MD_FILES if p.exists()]

INLINE = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REFDEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$", re.M)
FENCE = re.compile(r"^(```|~~~).*?^\1", re.M | re.S)
CODE = re.compile(r"`[^`\n]*`")


def links(text):
    text = CODE.sub("", FENCE.sub("", text))
    return INLINE.findall(text) + REFDEF.findall(text)


def broken(md):
    bad = []
    for target in links(md.read_text(encoding="utf-8")):
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
            continue
        path = unquote(target.split("#", 1)[0].split("?", 1)[0])
        if not path:
            continue
        resolved = (REPO / path.lstrip("/")) if path.startswith("/") else (md.parent / path)
        if not resolved.exists():
            bad.append(target)
    return bad


@pytest.mark.parametrize("md", MD_FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_relative_links_resolve(md):
    bad = broken(md)
    assert not bad, f"{len(bad)} broken link(s) in {md.relative_to(REPO)}: {bad}"
