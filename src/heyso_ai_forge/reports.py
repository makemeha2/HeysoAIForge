"""Role-report control directive parsing."""
from __future__ import annotations

import re
from dataclasses import dataclass

_CONTROL_RE = re.compile(r"^\s*CONTROL\s*:\s*$", re.IGNORECASE)
_KEY_VALUE_RE = re.compile(r"^\s*([A-Z_]+|Decision)\s*:\s*(.*?)\s*$", re.IGNORECASE)

VALID_DECISIONS = {"COMPLETED", "REWORK_REQUIRED", "BLOCKED"}
CONTROL_KEYS = {
    "ROLE",
    "BE_REQUIRED",
    "FE_REQUIRED",
    "REWORK_REQUIRED",
    "REWORK_TARGETS",
    "QA_ALLOWED",
    "DECISION",
}


@dataclass
class ControlDirectives:
    has_control_block: bool = False
    role: str | None = None
    decision: str | None = None
    be_required: bool | None = None
    fe_required: bool | None = None
    rework_required: bool | None = None
    rework_targets: list[str] | None = None
    qa_allowed: bool | None = None


ReportDirectives = ControlDirectives


def _to_bool(token: str) -> bool | None:
    t = token.strip().lower().rstrip(",;")
    if t in {"true", "yes", "y", "1", "required", "needed"}:
        return True
    if t in {"false", "no", "n", "0", "skip", "skipped", "none", "not_required"}:
        return False
    return None


def _to_targets(raw: str) -> list[str]:
    value = raw.strip()
    if not value or value.lower().rstrip(",;") in {"none", "null", "n/a", "-"}:
        return []
    return [t.strip() for t in re.split(r"[,\s]+", value) if t.strip()]


def _apply_directive(directives: ControlDirectives, key: str, value: str) -> None:
    k = key.strip().upper()
    if k == "ROLE" and directives.role is None:
        directives.role = value.strip() or None
    elif k == "DECISION" and directives.decision is None:
        decision = value.strip().upper().rstrip(".,;:")
        if decision in VALID_DECISIONS:
            directives.decision = decision
    elif k == "BE_REQUIRED" and directives.be_required is None:
        directives.be_required = _to_bool(value)
    elif k == "FE_REQUIRED" and directives.fe_required is None:
        directives.fe_required = _to_bool(value)
    elif k == "REWORK_REQUIRED" and directives.rework_required is None:
        directives.rework_required = _to_bool(value)
    elif k == "REWORK_TARGETS" and directives.rework_targets is None:
        directives.rework_targets = _to_targets(value)
    elif k == "QA_ALLOWED" and directives.qa_allowed is None:
        directives.qa_allowed = _to_bool(value)


def parse_report_directives(text: str) -> ControlDirectives:
    directives = ControlDirectives()
    if not text:
        return directives

    lines = text.splitlines()
    first_idx = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first_idx is None:
        return directives

    if _CONTROL_RE.match(lines[first_idx]):
        directives.has_control_block = True
        for line in lines[first_idx + 1 :]:
            if not line.strip():
                break
            m = _KEY_VALUE_RE.match(line)
            if not m:
                break
            key = m.group(1).strip().upper()
            if key not in CONTROL_KEYS:
                break
            _apply_directive(directives, key, m.group(2))
        return directives

    # Legacy compatibility: old reports had directives anywhere in the report.
    for line in lines:
        m = _KEY_VALUE_RE.match(line)
        if not m:
            continue
        _apply_directive(directives, m.group(1), m.group(2))

    return directives
