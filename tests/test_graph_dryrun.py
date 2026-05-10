"""전체 그래프 dry-run E2E (Mock LLM)."""
from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from heyso_ai_forge.config import build_role_configs
from heyso_ai_forge.graph.builder import build_graph
from heyso_ai_forge.graph.nodes import NodeContext
from heyso_ai_forge.graph.state import initial_state
from heyso_ai_forge.llm.client import MockLlmClient, RoutingLlmClient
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


class BeOnlyFactory:
    def __call__(self, model: str, system: str, user: str) -> str:
        if "QA 결과" in user:
            return "CONTROL:\nROLE: leader_final\nDECISION: COMPLETED\n\n# Final\n"
        if "BE 리뷰" in user or "FE 리뷰" in user:
            return (
                "CONTROL:\n"
                "ROLE: leader_review\n"
                "BE_REQUIRED: true\n"
                "FE_REQUIRED: false\n"
                "REWORK_REQUIRED: false\n"
                "REWORK_TARGETS: none\n"
                "QA_ALLOWED: true\n"
                "DECISION: COMPLETED\n\n"
                "# Leader Review\n"
            )
        if "BE 작업 결과" in user:
            return "CONTROL:\nROLE: be_reviewer\nDECISION: COMPLETED\n\n# BE Review\n"
        if "리더 작업지시" in user and "BE 프롬프트" in system:
            return "CONTROL:\nROLE: be_dev\nDECISION: COMPLETED\n\n# BE Dev\n"
        if "리더 리뷰" in user:
            return "CONTROL:\nROLE: qa\nDECISION: COMPLETED\n\n# QA\n"
        return (
            "CONTROL:\n"
            "ROLE: leader\n"
            "BE_REQUIRED: true\n"
            "FE_REQUIRED: false\n"
            "REWORK_REQUIRED: false\n"
            "REWORK_TARGETS: none\n"
            "QA_ALLOWED: false\n"
            "DECISION: COMPLETED\n\n"
            "# Leader\n"
        )


class FeOnlyFactory:
    def __call__(self, model: str, system: str, user: str) -> str:
        if "QA 결과" in user:
            return "CONTROL:\nROLE: leader_final\nDECISION: COMPLETED\n\n# Final\n"
        if "BE 리뷰" in user or "FE 리뷰" in user:
            return (
                "CONTROL:\n"
                "ROLE: leader_review\n"
                "BE_REQUIRED: false\n"
                "FE_REQUIRED: true\n"
                "REWORK_REQUIRED: false\n"
                "REWORK_TARGETS: none\n"
                "QA_ALLOWED: true\n"
                "DECISION: COMPLETED\n\n"
                "# Leader Review\n"
            )
        if "FE 작업 결과" in user:
            return "CONTROL:\nROLE: fe_reviewer\nDECISION: COMPLETED\n\n# FE Review\n"
        if "리더 작업지시" in user and "FE 프롬프트" in system:
            return "CONTROL:\nROLE: fe_dev\nDECISION: COMPLETED\n\n# FE Dev\n"
        if "리더 리뷰" in user:
            return "CONTROL:\nROLE: qa\nDECISION: COMPLETED\n\n# QA\n"
        return (
            "CONTROL:\n"
            "ROLE: leader\n"
            "BE_REQUIRED: false\n"
            "FE_REQUIRED: true\n"
            "REWORK_REQUIRED: false\n"
            "REWORK_TARGETS: none\n"
            "QA_ALLOWED: false\n"
            "DECISION: COMPLETED\n\n"
            "# Leader\n"
        )


async def _run_with_factory(tmp_path: Path, factory):
    plan_name = "sample"
    _make_plan_dir(tmp_path)
    paths = resolve_plan_paths(plan_name, root=tmp_path)
    paths.ensure()
    mock = MockLlmClient(response_factory=factory)

    class FactoryRoutingClient(RoutingLlmClient):
        async def complete(self, *, model, system, user, on_delta=None, max_tokens=8192):
            return await mock.complete(
                model=model, system=system, user=user, on_delta=on_delta, max_tokens=max_tokens
            )

    roles = build_role_configs(paths)
    llm = FactoryRoutingClient(dry_run=False)
    ctx = NodeContext(roles=roles, llm=llm, plan_dir=paths.plan_dir, enable_tool_agents=False)

    db = paths.runtime_dir / "ckpt_factory.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        graph = build_graph(ctx, checkpointer=saver)
        config = {"configurable": {"thread_id": f"{plan_name}:factory"}}
        state = initial_state(
            plan_name=plan_name,
            run_id="factory",
            plan_dir=paths.plan_dir,
            reports_dir=paths.reports_dir,
            runtime_dir=paths.runtime_dir,
            owner_directives="",
            plan_text="실행 목표.",
            dry_run=False,
        )
        async for _mode, _payload in graph.astream(
            state, config=config, stream_mode=["updates", "custom"]
        ):
            pass
        return paths, (await graph.aget_state(config)).values


@pytest.mark.asyncio
async def test_be_only_flow_skips_fe_chain_and_reaches_final(tmp_path: Path):
    paths, snap = await _run_with_factory(tmp_path, BeOnlyFactory())

    assert snap["be_required"] is True
    assert snap["fe_required"] is False
    assert snap["be_dev_report"] != "SKIPPED"
    assert snap["be_reviewer_report"] != "SKIPPED"
    assert snap["fe_dev_report"] == "SKIPPED"
    assert snap["fe_reviewer_report"] == "SKIPPED"
    assert snap["qa_allowed"] is True
    assert snap["final_decision"] == "COMPLETED"
    stdin = (paths.logs_dir / "leader_review.factory.stdin.txt").read_text(encoding="utf-8")
    assert "FE 결과: SKIPPED" in stdin
    assert "## FE 결과\nSKIPPED" not in stdin


@pytest.mark.asyncio
async def test_fe_only_flow_skips_be_chain_and_reaches_final(tmp_path: Path):
    paths, snap = await _run_with_factory(tmp_path, FeOnlyFactory())

    assert snap["be_required"] is False
    assert snap["fe_required"] is True
    assert snap["be_dev_report"] == "SKIPPED"
    assert snap["be_reviewer_report"] == "SKIPPED"
    assert snap["fe_dev_report"] != "SKIPPED"
    assert snap["fe_reviewer_report"] != "SKIPPED"
    assert snap["qa_allowed"] is True
    assert snap["final_decision"] == "COMPLETED"
    stdin = (paths.logs_dir / "leader_review.factory.stdin.txt").read_text(encoding="utf-8")
    assert "BE 결과: SKIPPED" in stdin
    assert "## BE 결과\nSKIPPED" not in stdin


class QaBlockedFactory(BeOnlyFactory):
    def __call__(self, model: str, system: str, user: str) -> str:
        if "BE 리뷰" in user or "FE 리뷰" in user:
            return (
                "CONTROL:\n"
                "ROLE: leader_review\n"
                "BE_REQUIRED: true\n"
                "FE_REQUIRED: false\n"
                "REWORK_REQUIRED: false\n"
                "REWORK_TARGETS: none\n"
                "QA_ALLOWED: false\n"
                "DECISION: BLOCKED\n\n"
                "# Leader Review\n"
            )
        return super().__call__(model, system, user)


@pytest.mark.asyncio
async def test_qa_not_allowed_blocks_before_qa(tmp_path: Path):
    paths, snap = await _run_with_factory(tmp_path, QaBlockedFactory())

    assert snap["final_decision"] == "BLOCKED"
    assert snap["blocked_reason"] == "QA_ALLOWED is not true"
    assert snap.get("qa_report") is None
    assert not (paths.logs_dir / "qa.factory.stdin.txt").exists()


class TaskExtractionFactory(BeOnlyFactory):
    def __call__(self, model: str, system: str, user: str) -> str:
        if "리더 작업지시" not in user and "BE 결과" not in user:
            return (
                "CONTROL:\n"
                "ROLE: leader\n"
                "BE_REQUIRED: true\n"
                "FE_REQUIRED: false\n"
                "REWORK_REQUIRED: false\n"
                "REWORK_TARGETS: none\n"
                "QA_ALLOWED: false\n"
                "DECISION: COMPLETED\n\n"
                "## Backend (`task_be.md`)\n"
                "```markdown\n"
                "# BE TASK ONLY\n"
                "- backend specific\n"
                "```\n\n"
                "## Frontend (`task_fe.md`)\n"
                "```markdown\n"
                "# FE TASK ONLY\n"
                "- frontend specific\n"
                "```\n"
            )
        return super().__call__(model, system, user)


@pytest.mark.asyncio
async def test_leader_tasks_are_saved_and_used_for_dev_prompt(tmp_path: Path):
    paths, _snap = await _run_with_factory(tmp_path, TaskExtractionFactory())

    task_be = paths.tasks_dir / "factory" / "task_be.md"
    task_fe = paths.tasks_dir / "factory" / "task_fe.md"
    assert task_be.exists()
    assert task_fe.exists()
    assert "BE TASK ONLY" in task_be.read_text(encoding="utf-8")
    be_stdin = (paths.logs_dir / "be_dev.factory.stdin.txt").read_text(encoding="utf-8")
    assert "BE TASK ONLY" in be_stdin
    assert "FE TASK ONLY" not in be_stdin
