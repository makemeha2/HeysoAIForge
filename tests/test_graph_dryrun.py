"""전체 그래프 dry-run E2E (Mock LLM)."""
from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from heyso_ai_forge.config import build_role_configs
from heyso_ai_forge.graph.builder import build_graph
from heyso_ai_forge.graph.nodes import NodeContext
from heyso_ai_forge.graph.state import initial_state
from heyso_ai_forge.llm.client import RoutingLlmClient
from heyso_ai_forge.paths import resolve_plan_paths


def _make_plan_dir(tmp_path: Path) -> Path:
    plan_name = "sample"
    plans = tmp_path / "HeysoDiaryDocs" / "docs" / "plans" / plan_name
    plans.mkdir(parents=True)
    (plans / "prompt_leader.md").write_text("# 리더 프롬프트\n", encoding="utf-8")
    (plans / "prompt_backend.md").write_text("# BE 프롬프트\n", encoding="utf-8")
    (plans / "prompt_frontend.md").write_text("# FE 프롬프트\n", encoding="utf-8")
    (plans / "prompt_reviewer.md").write_text("# 리뷰어 프롬프트(공용)\n", encoding="utf-8")
    (plans / "prompt_qa.md").write_text("# QA 프롬프트\n", encoding="utf-8")
    (plans / "plan.md").write_text("# Plan\n실행 목표.\n", encoding="utf-8")
    return plans


@pytest.mark.asyncio
async def test_full_cycle_dry_run(tmp_path: Path):
    plan_name = "sample"
    _make_plan_dir(tmp_path)
    paths = resolve_plan_paths(plan_name, root=tmp_path)
    paths.ensure()

    roles = build_role_configs(paths)
    llm = RoutingLlmClient(dry_run=True)
    ctx = NodeContext(roles=roles, llm=llm, plan_dir=paths.plan_dir, max_rework_passes=1)

    db = paths.runtime_dir / "ckpt.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        graph = build_graph(ctx, checkpointer=saver)
        config = {"configurable": {"thread_id": f"{plan_name}:t1"}}

        state = initial_state(
            plan_name=plan_name,
            run_id="t1",
            plan_dir=paths.plan_dir,
            reports_dir=paths.reports_dir,
            runtime_dir=paths.runtime_dir,
            owner_directives="DB 스키마 변경 금지",
            plan_text="실행 목표.",
            dry_run=True,
        )

        events: list[dict] = []
        async for mode, payload in graph.astream(
            state, config=config, stream_mode=["updates", "custom"]
        ):
            if mode == "custom":
                events.append(payload)

        snap = (await graph.aget_state(config)).values

    # 모든 노드가 실행되었는지 (이벤트 기준)
    seen_nodes = {e.get("node") for e in events if e.get("event") == "node_start"}
    assert {"leader", "be_dev", "fe_dev", "be_reviewer", "fe_reviewer", "leader_review", "qa", "leader_final"} <= seen_nodes

    # mock 응답 기본은 BE/FE False → SKIPPED
    assert snap["be_dev_report"] == "SKIPPED"
    assert snap["fe_dev_report"] == "SKIPPED"
    assert snap["be_reviewer_report"] == "SKIPPED"
    assert snap["fe_reviewer_report"] == "SKIPPED"
    assert snap["final_decision"] == "COMPLETED"

    # 리포트 파일이 디스크에 저장되었는지
    assert (paths.reports_dir / "leader_report.md").exists()
    assert (paths.reports_dir / "leader_review_report.md").exists()
    assert (paths.reports_dir / "qa_report.md").exists()
    assert (paths.reports_dir / "leader_final_report.md").exists()

    # stdin / out 로그가 run_id별로 생성되었는지 (BE/FE는 SKIPPED라 미생성)
    assert (paths.logs_dir / "leader.t1.stdin.txt").exists()
    assert (paths.logs_dir / "leader.t1.out.log").exists()
    assert (paths.logs_dir / "qa.t1.stdin.txt").exists()
    assert (paths.logs_dir / "qa.t1.out.log").exists()
