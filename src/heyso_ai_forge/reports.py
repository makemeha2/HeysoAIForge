"""Role-report directive parsing.

Ports the regex-based directive extraction from agent-common.ps1
``Get-ReportDirectives``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_DECISION_RE = re.compile(r"^\s*Decision\s*:\s*(\S.*?)\s*$", re.IGNORECASE)
_BE_RE = re.compile(r"^\s*BE_REQUIRED\s*:\s*(\S+)\s*$", re.IGNORECASE)
_FE_RE = re.compile(r"^\s*FE_REQUIRED\s*:\s*(\S+)\s*$", re.IGNORECASE)
_REWORK_RE = re.compile(r"^\s*REWORK_REQUIRED\s*:\s*(\S+)\s*$", re.IGNORECASE)
_REWORK_TARGETS_RE = re.compile(r"^\s*REWORK_TARGETS\s*:\s*(.+?)\s*$", re.IGNORECASE)

VALID_DECISIONS = {"COMPLETED", "REWORK_REQUIRED", "BLOCKED"}


@dataclass
class ReportDirectives:
    decision: str | None = None
    be_required: bool | None = None
    fe_required: bool | None = None
    rework_required: bool | None = None
    rework_targets: list[str] | None = None


def _to_bool(token: str) -> bool | None:
    t = token.strip().lower().rstrip(",;")
    if t in {"true", "yes", "y", "1", "required", "needed"}:
        return True
    if t in {"false", "no", "n", "0", "skip", "skipped", "none", "not_required"}:
        return False
    return None


def parse_report_directives(text: str) -> ReportDirectives:
    directives = ReportDirectives()
    if not text:
        return directives

    for line in text.splitlines():
        if directives.decision is None:
            m = _DECISION_RE.match(line)
            if m:
                value = m.group(1).strip().upper().rstrip(".,;:")
                if value in VALID_DECISIONS:
                    directives.decision = value
                continue
        if directives.be_required is None:
            m = _BE_RE.match(line)
            if m:
                directives.be_required = _to_bool(m.group(1))
                continue
        if directives.fe_required is None:
            m = _FE_RE.match(line)
            if m:
                directives.fe_required = _to_bool(m.group(1))
                continue
        if directives.rework_required is None:
            m = _REWORK_RE.match(line)
            if m:
                directives.rework_required = _to_bool(m.group(1))
                continue
        if directives.rework_targets is None:
            m = _REWORK_TARGETS_RE.match(line)
            if m:
                raw = m.group(1)
                tokens = [t.strip() for t in re.split(r"[,\s]+", raw) if t.strip()]
                directives.rework_targets = tokens

    return directives
