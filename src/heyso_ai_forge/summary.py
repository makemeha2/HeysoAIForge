"""사이클 요약 파일 작성 (cycle_summary.md / cycle_summary.json).

기존 PowerShell 도구의 출력 형식과 호환되도록 작성한다.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import RoleName
from .graph.state import CycleState, RoleRunRecord
from .paths import PlanPaths


def write_cycle_summary(
    *,
    state: CycleState,
    paths: PlanPaths,
    started_at: datetime,
    finished_at: datetime,
) -> tuple[Path, Path]:
    md_path = paths.reports_dir / "cycle_summary.md"
    json_path = paths.dashboard_dir / "cycle_summary.json"

    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    role_runs: list[RoleRunRecord] = list(state.get("role_runs", []))
    final_decision = state.get("final_decision") or "(미정)"

    md_path.write_text(_render_markdown(state, role_runs, started_at, finished_at), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            _render_json(state, role_runs, started_at, finished_at, paths),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # run_{runId}.json
    run_id = state.get("run_id") or "run"
    run_path = paths.runs_dir / f"run_{run_id}.json"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(
        json.dumps(
            _render_json(state, role_runs, started_at, finished_at, paths),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return md_path, json_path


def _fmt_dt(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _render_markdown(
    state: CycleState,
    role_runs: list[RoleRunRecord],
    started_at: datetime,
    finished_at: datetime,
) -> str:
    lines: list[str] = []
    lines.append("# Cycle Summary")
    lines.append("")
    lines.append(f"- plan: `{state.get('plan_name', '')}`")
    lines.append(f"- run_id: `{state.get('run_id', '')}`")
    lines.append(f"- started: {_fmt_dt(started_at)}")
    lines.append(f"- finished: {_fmt_dt(finished_at)}")
    lines.append(f"- duration: {(finished_at - started_at).total_seconds():.1f}s")
    lines.append(f"- decision: **{state.get('final_decision') or '(미정)'}**")
    lines.append(f"- rework_passes_used: {state.get('rework_passes_used', 0)}")
    if state.get("stop_requested"):
        lines.append("- ⚠️ stop_requested: True (graceful 중단)")
    lines.append("")
    lines.append("## 역할별 실행 결과")
    lines.append("")
    lines.append("| 역할 | 모델 | provider | 상태 | in tokens | out tokens | tools | 초 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    total_in = 0
    total_out = 0
    for r in role_runs:
        total_in += r.get("input_tokens", 0) or 0
        total_out += r.get("output_tokens", 0) or 0
        lines.append(
            f"| {r.get('role','')} | {r.get('model','')} | {r.get('provider','')} | "
            f"{r.get('status','')} | {r.get('input_tokens',0)} | {r.get('output_tokens',0)} | "
            f"{r.get('tool_calls',0)} | "
            f"{r.get('elapsed_sec',0):.1f} |"
        )
    lines.append("")
    lines.append(f"**총 입력 토큰**: {total_in}  /  **총 출력 토큰**: {total_out}")
    lines.append("")
    return "\n".join(lines) + "\n"


def _render_json(
    state: CycleState,
    role_runs: list[RoleRunRecord],
    started_at: datetime,
    finished_at: datetime,
    paths: PlanPaths,
) -> dict:
    return {
        "planName": state.get("plan_name", ""),
        "runId": state.get("run_id", ""),
        "startedAt": _fmt_dt(started_at),
        "finishedAt": _fmt_dt(finished_at),
        "durationSec": (finished_at - started_at).total_seconds(),
        "finalDecision": state.get("final_decision") or None,
        "reworkPassesUsed": state.get("rework_passes_used", 0),
        "stopRequested": bool(state.get("stop_requested")),
        "agents": [dict(r) for r in role_runs],
        "totals": {
            "inputTokens": sum((r.get("input_tokens", 0) or 0) for r in role_runs),
            "outputTokens": sum((r.get("output_tokens", 0) or 0) for r in role_runs),
            "toolCalls": sum((r.get("tool_calls", 0) or 0) for r in role_runs),
        },
        "reportFiles": {
            role: str(paths.reports_dir / fname)
            for role, fname in _REPORT_FILES.items()
            if (paths.reports_dir / fname).exists()
        },
    }


_REPORT_FILES: dict[RoleName, str] = {
    "leader": "leader_report.md",
    "be_dev": "be_dev_report.md",
    "fe_dev": "fe_dev_report.md",
    "be_reviewer": "be_reviewer_report.md",
    "fe_reviewer": "fe_reviewer_report.md",
    "leader_review": "leader_review_report.md",
    "qa": "qa_report.md",
    "leader_final": "leader_final_report.md",
}
