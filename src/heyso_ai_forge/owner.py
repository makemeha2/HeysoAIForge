"""Owner directive extraction.

Scans plan documents for human "owner" instructions that must take
precedence over every other prompt. Recognised markers (case-insensitive):

* A markdown heading whose title starts with ``Owner`` — the entire section
  body until the next heading of equal-or-higher level is captured.
* Inline lines starting with ``Owner:`` / ``👤 Owner:`` / ``Owner -``.
"""
from __future__ import annotations

import re
from pathlib import Path

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_OWNER_HEADING_TITLE_RE = re.compile(r"^(?:👤\s*)?owner\b", re.IGNORECASE)
_INLINE_RE = re.compile(r"^\s*(?:👤\s*)?Owner\s*[:：\-]\s*(.+?)\s*$", re.IGNORECASE)


def extract_owner_directives(text: str) -> str:
    """Return concatenated owner directive blocks. Empty string if none."""
    if not text:
        return ""

    lines = text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        heading_match = _HEADING_RE.match(line)
        if heading_match and _OWNER_HEADING_TITLE_RE.match(heading_match.group(2)):
            level = len(heading_match.group(1))
            j = i + 1
            body: list[str] = []
            while j < n:
                next_heading = _HEADING_RE.match(lines[j])
                if next_heading and len(next_heading.group(1)) <= level:
                    break
                body.append(lines[j])
                j += 1
            block = "\n".join(body).strip()
            if block:
                out.append(block)
            i = j
            continue

        inline = _INLINE_RE.match(line)
        if inline:
            out.append(inline.group(1).strip())

        i += 1

    return "\n\n".join(out).strip()


def extract_owner_directives_from_files(*paths: Path) -> str:
    chunks: list[str] = []
    for p in paths:
        if p and p.exists() and p.is_file():
            try:
                txt = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                txt = p.read_text(encoding="utf-8-sig", errors="replace")
            block = extract_owner_directives(txt)
            if block:
                chunks.append(block)
    return "\n\n".join(chunks).strip()
