"""--start-at 지원을 위한 상태 복원.

이미 일부 단계까지 산출된 plan(reports/*.md 가 디스크에 존재)을
다시 실행할 때, 기존 보고서를 읽어서 ``CycleState`` 초기값을 채운다.
재시작할 노드 이전 단계의 출력은 모두 state 에 들어있어야 한다.
"""
from __future__ import annotations

from pathlib import Path

from .config import RoleName, build_role_configs
from .graph.state import CycleState, initial_state
from .paths import PlanPaths
from .reports import parse_report_directives

# 각 시작 노드별로 "사전에 필요한 보고서들"
START_PREREQS: dict[str, tuple[RoleName, ...]] = {
    "leader": (),
    "be_dev": ("leader",),
    "fe_dev": ("leader",),
    "be_reviewer": ("leader", "be_dev"),
    "fe_reviewer": ("leader", "fe_dev"),
    "leader_review": ("leader", "be_dev", "fe_dev", "be_reviewer", "fe_reviewer"),
    "qa": ("leader", "be_dev", "fe_dev", "be_reviewer", "fe_reviewer", "leader_review"),
    "leader_final": (
        "leader",
        "be_dev",
        "fe_dev",
        "be_reviewer",
        "fe_reviewer",
        "leader_review",
        "qa",
    ),
}

REPORT_KEY: dict[RoleName, str] = {
    "leader": "leader_report",
    "be_dev": "be_dev_report",
    "fe_dev": "fe_dev_report",
    "be_reviewer": "be_reviewer_report",
    "fe_reviewer": "fe_reviewer_report",
    "leader_review": "leader_review_report",
    "qa": "qa_report",
    "leader_final": "leader_final_report",
}


def load_existing_state(
    *,
    paths: PlanPaths,
    plan_name: str,
    run_id: str,
    start_at: str,
    owner_directives: str,
    plan_text: str,
    dry_run: bool,
) -> CycleState:
    state = initial_state(
        plan_name=plan_name,
        run_id=run_id,
        plan_dir=paths.plan_dir,
        reports_dir=paths.reports_dir,
        runtime_dir=paths.runtime_dir,
        owner_directives=owner_directives,
        plan_text=plan_text,
        dry_run=dry_run,
    )

    if start_at == "leader":
        return state

    roles = build_role_configs(paths)
    prereqs = START_PREREQS.get(start_at, ())
    missing: list[str] = []

    for role in prereqs:
        report_path: Path = roles[role].report_path
        if not report_path.exists():
            missing.append(report_path.name)
            continue
        text = report_path.read_text(encoding="utf-8").strip()
        state[REPORT_KEY[role]] = text

        if text == "SKIPPED":
            continue

        # leader 결과에서 BE/FE 요구 여부 복원
        if role == "leader":
            d = parse_report_directives(text)
            state["be_required"] = (
                bool(d.be_required) if d.be_required is not None else True
            )
            state["fe_required"] = (
                bool(d.fe_required) if d.fe_required is not None else True
            )
        elif role == "leader_review":
            d = parse_report_directives(text)
            state["rework_required"] = bool(d.rework_required)
            state["rework_targets"] = d.rework_targets or []
            state["qa_allowed"] = d.qa_allowed is True

    if missing:
        raise FileNotFoundError(
            f"--start-at {start_at} 실행에 필요한 선행 보고서가 없습니다: {missing}\n"
            f"  → {paths.reports_dir} 에 해당 파일이 있어야 합니다."
        )

    return state
