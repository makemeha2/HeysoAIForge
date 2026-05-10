"""사이클 실행 상태(CycleState).

각 노드는 ``dict`` (TypedDict와 호환) 부분 업데이트를 반환하고
LangGraph가 reducer로 병합한다. 리스트 필드는 add reducer 사용.
"""
from __future__ import annotations

from operator import add
from pathlib import Path
from typing import Annotated, TypedDict


class RoleRunRecord(TypedDict, total=False):
    role: str
    model: str
    provider: str
    status: str  # pending | running | done | skipped | failed
    input_tokens: int | None
    output_tokens: int | None
    elapsed_sec: float
    tool_calls: int
    token_usage_unknown: bool
    error: str


class CycleState(TypedDict, total=False):
    # 식별
    plan_name: str
    run_id: str

    # 경로 (직렬화 가능한 문자열로 저장)
    plan_dir: str
    reports_dir: str
    runtime_dir: str

    # 입력 컨텍스트
    owner_directives: str
    plan_text: str

    # 역할별 보고서 (마크다운 원문 또는 None)
    leader_report: str | None
    be_dev_report: str | None
    fe_dev_report: str | None
    be_reviewer_report: str | None
    fe_reviewer_report: str | None
    leader_review_report: str | None
    qa_report: str | None
    leader_final_report: str | None

    # 보고서 지시 파싱 결과
    be_required: bool
    fe_required: bool
    rework_required: bool
    rework_targets: list[str]
    qa_allowed: bool
    final_decision: str  # COMPLETED | REWORK_REQUIRED | BLOCKED
    blocked_reason: str

    # 실행 메타
    rework_passes_used: int
    role_runs: Annotated[list[RoleRunRecord], add]
    tool_calls_used: Annotated[int, add]
    stop_requested: bool
    dry_run: bool


def initial_state(
    *,
    plan_name: str,
    run_id: str,
    plan_dir: Path,
    reports_dir: Path,
    runtime_dir: Path,
    owner_directives: str,
    plan_text: str,
    dry_run: bool,
) -> CycleState:
    return {
        "plan_name": plan_name,
        "run_id": run_id,
        "plan_dir": str(plan_dir),
        "reports_dir": str(reports_dir),
        "runtime_dir": str(runtime_dir),
        "owner_directives": owner_directives,
        "plan_text": plan_text,
        "leader_report": None,
        "be_dev_report": None,
        "fe_dev_report": None,
        "be_reviewer_report": None,
        "fe_reviewer_report": None,
        "leader_review_report": None,
        "qa_report": None,
        "leader_final_report": None,
        "be_required": False,
        "fe_required": False,
        "rework_required": False,
        "rework_targets": [],
        "qa_allowed": False,
        "final_decision": "",
        "blocked_reason": "",
        "rework_passes_used": 0,
        "role_runs": [],
        "tool_calls_used": 0,
        "stop_requested": False,
        "dry_run": dry_run,
    }
