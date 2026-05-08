"""state_loader — SKIPPED 마커 파일 처리 검증."""
from __future__ import annotations

from pathlib import Path

import pytest

from heyso_ai_forge.config import build_role_configs
from heyso_ai_forge.paths import resolve_plan_paths
from heyso_ai_forge.state_loader import load_existing_state


def _make_plan_dir(tmp_path: Path) -> None:
    plans = tmp_path / "HeysoDiaryDocs" / "docs" / "plans" / "sl_test"
    plans.mkdir(parents=True)
    for name in ("prompt_leader.md", "prompt_backend.md", "prompt_frontend.md",
                 "prompt_reviewer.md", "prompt_qa.md"):
        (plans / name).write_text(f"# {name}\n", encoding="utf-8")
    (plans / "plan.md").write_text("# Plan\n", encoding="utf-8")


def test_start_at_leader_review_with_skipped_be_fe(tmp_path: Path):
    """be_dev/fe_dev 가 SKIPPED 마커 파일로 저장되어 있을 때
    --start-at leader_review 가 FileNotFoundError 없이 상태를 복원한다."""
    _make_plan_dir(tmp_path)
    paths = resolve_plan_paths("sl_test", root=tmp_path)
    paths.ensure()

    roles = build_role_configs(paths)

    # leader 보고서 작성 (BE/FE 미요구)
    leader_rpt = roles["leader"].report_path
    leader_rpt.parent.mkdir(parents=True, exist_ok=True)
    leader_rpt.write_text(
        "# Leader\nBE_REQUIRED: false\nFE_REQUIRED: false\nDecision: COMPLETED\n",
        encoding="utf-8",
    )

    # be/fe dev + reviewer 에 SKIPPED 마커 기록
    for role in ("be_dev", "fe_dev", "be_reviewer", "fe_reviewer"):
        p = roles[role].report_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("SKIPPED", encoding="utf-8")

    state = load_existing_state(
        paths=paths,
        plan_name="sl_test",
        run_id="r1",
        start_at="leader_review",
        owner_directives="",
        plan_text="Plan",
        dry_run=True,
    )

    assert state["be_required"] is False
    assert state["fe_required"] is False
    assert state["be_dev_report"] == "SKIPPED"
    assert state["fe_dev_report"] == "SKIPPED"
    assert state["be_reviewer_report"] == "SKIPPED"
    assert state["fe_reviewer_report"] == "SKIPPED"


def test_start_at_qa_restores_dev_and_reviewer_reports(tmp_path: Path):
    _make_plan_dir(tmp_path)
    paths = resolve_plan_paths("sl_test", root=tmp_path)
    paths.ensure()

    roles = build_role_configs(paths)
    roles["leader"].report_path.parent.mkdir(parents=True, exist_ok=True)
    roles["leader"].report_path.write_text(
        "# Leader\nBE_REQUIRED: true\nFE_REQUIRED: true\n", encoding="utf-8"
    )
    roles["be_dev"].report_path.write_text("BE DEV OUTPUT", encoding="utf-8")
    roles["fe_dev"].report_path.write_text("FE DEV OUTPUT", encoding="utf-8")
    roles["be_reviewer"].report_path.write_text("BE REVIEW OUTPUT", encoding="utf-8")
    roles["fe_reviewer"].report_path.write_text("FE REVIEW OUTPUT", encoding="utf-8")
    roles["leader_review"].report_path.write_text(
        "# Leader Review\nREWORK_REQUIRED: false\n", encoding="utf-8"
    )

    state = load_existing_state(
        paths=paths,
        plan_name="sl_test",
        run_id="r1",
        start_at="qa",
        owner_directives="",
        plan_text="Plan",
        dry_run=True,
    )
    assert state["be_dev_report"] == "BE DEV OUTPUT"
    assert state["fe_dev_report"] == "FE DEV OUTPUT"
    assert state["be_reviewer_report"] == "BE REVIEW OUTPUT"
    assert state["fe_reviewer_report"] == "FE REVIEW OUTPUT"
    assert "Leader Review" in (state["leader_review_report"] or "")


def test_start_at_leader_final_restores_qa(tmp_path: Path):
    _make_plan_dir(tmp_path)
    paths = resolve_plan_paths("sl_test", root=tmp_path)
    paths.ensure()

    roles = build_role_configs(paths)
    roles["leader"].report_path.parent.mkdir(parents=True, exist_ok=True)
    roles["leader"].report_path.write_text(
        "# Leader\nBE_REQUIRED: true\nFE_REQUIRED: true\n", encoding="utf-8"
    )
    for r in ("be_dev", "fe_dev", "be_reviewer", "fe_reviewer"):
        roles[r].report_path.write_text(f"{r.upper()} OUT", encoding="utf-8")
    roles["leader_review"].report_path.write_text("# LR\nREWORK_REQUIRED: false\n", encoding="utf-8")
    roles["qa"].report_path.write_text("QA OUTPUT", encoding="utf-8")

    state = load_existing_state(
        paths=paths,
        plan_name="sl_test",
        run_id="r1",
        start_at="leader_final",
        owner_directives="",
        plan_text="Plan",
        dry_run=True,
    )
    assert state["qa_report"] == "QA OUTPUT"
    assert state["be_dev_report"] == "BE_DEV OUT"
