"""BE/FE 양쪽 모두 활성 + rework loop 검증.

MockLlmClient 팩토리를 role 단계에 따라 다르게 동작시킨다:
- leader: BE_REQUIRED:true, FE_REQUIRED:true
- leader_review 1회차: REWORK_REQUIRED:true
- leader_review 2회차 이후: REWORK_REQUIRED:false, Decision:COMPLETED
"""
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


def _make_plan_dir(tmp_path: Path) -> None:
    plans = tmp_path / "HeysoDiaryDocs" / "docs" / "plans" / "rework_test"
    plans.mkdir(parents=True)
    for name in ("prompt_leader.md", "prompt_backend.md", "prompt_frontend.md",
                 "prompt_reviewer.md", "prompt_qa.md"):
        (plans / name).write_text(f"# {name}\n", encoding="utf-8")
    (plans / "plan.md").write_text("# Rework Plan\n", encoding="utf-8")


class ReworkAwareMockFactory:
    """leader_review 첫 호출에서 REWORK, 이후 COMPLETED."""

    def __init__(self):
        self.leader_review_calls = 0

    def __call__(self, model: str, system: str, user: str) -> str:
        # leader_review 여부는 user 컨텍스트로 구분
        is_leader_review = "리더 리뷰" in user or "BE 리뷰" in user or "FE 리뷰" in user

        if is_leader_review:
            self.leader_review_calls += 1
            if self.leader_review_calls == 1:
                return (
                    "CONTROL:\n"
                    "ROLE: leader_review\n"
                    "BE_REQUIRED: true\n"
                    "FE_REQUIRED: true\n"
                    "REWORK_REQUIRED: true\n"
                    "REWORK_TARGETS: be_dev, fe_dev\n"
                    "QA_ALLOWED: false\n"
                    "DECISION: REWORK_REQUIRED\n\n"
                    "# Leader Review (1st pass)\n"
                )
            return (
                "CONTROL:\n"
                "ROLE: leader_review\n"
                "BE_REQUIRED: true\n"
                "FE_REQUIRED: true\n"
                "REWORK_REQUIRED: false\n"
                "REWORK_TARGETS: none\n"
                "QA_ALLOWED: true\n"
                "DECISION: COMPLETED\n\n"
                "# Leader Review (final)\n"
            )

        # leader (첫 진입: user가 plan.md만 있고 review 컨텍스트 없음)
        if "리더 작업지시" not in user and "BE 결과" not in user:
            return (
                "# Leader\n"
                "BE_REQUIRED: true\n"
                "FE_REQUIRED: true\n"
                "Decision: COMPLETED\n"
            )

        # leader_final
        if "QA 결과" in user:
            return "# Leader Final\nDecision: COMPLETED\n"

        return "# Mock Response\nDecision: COMPLETED\n"


@pytest.mark.asyncio
async def test_be_fe_both_active_and_rework_loop(tmp_path: Path):
    plan_name = "rework_test"
    _make_plan_dir(tmp_path)
    paths = resolve_plan_paths(plan_name, root=tmp_path)
    paths.ensure()

    factory = ReworkAwareMockFactory()
    mock = MockLlmClient(response_factory=factory)

    class FactoryRoutingClient(RoutingLlmClient):
        async def complete(self, *, model, system, user, on_delta=None, max_tokens=8192):
            return await mock.complete(
                model=model, system=system, user=user, on_delta=on_delta, max_tokens=max_tokens
            )

    llm = FactoryRoutingClient(dry_run=False)
    roles = build_role_configs(paths)
    ctx = NodeContext(
        roles=roles,
        llm=llm,
        plan_dir=paths.plan_dir,
        max_rework_passes=2,
        enable_tool_agents=False,
    )

    db = paths.runtime_dir / "ckpt.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        graph = build_graph(ctx, checkpointer=saver)
        config = {"configurable": {"thread_id": "rework-test"}}

        state = initial_state(
            plan_name=plan_name,
            run_id="r1",
            plan_dir=paths.plan_dir,
            reports_dir=paths.reports_dir,
            runtime_dir=paths.runtime_dir,
            owner_directives="",
            plan_text="Rework Plan",
            dry_run=False,
        )

        events: list[dict] = []
        async for mode, payload in graph.astream(
            state, config=config, stream_mode=["updates", "custom"]
        ):
            if mode == "custom":
                events.append(payload)

        snap = (await graph.aget_state(config)).values

    # be_dev / fe_dev 가 실제 동작 (skipped 아님)
    assert snap.get("be_dev_report") not in (None, "SKIPPED"), \
        f"be_dev_report was SKIPPED. snap={snap.get('be_dev_report')}"
    assert snap.get("fe_dev_report") not in (None, "SKIPPED"), \
        "fe_dev_report was SKIPPED."
    assert snap.get("be_reviewer_report") not in (None, "SKIPPED")
    assert snap.get("fe_reviewer_report") not in (None, "SKIPPED")

    # rework 가 적어도 1회 발생했음
    assert snap.get("rework_passes_used", 0) >= 1, "rework loop 가 실행되지 않았습니다."

    # 최종 결정이 있어야 함
    assert snap.get("final_decision") == "COMPLETED"

    # leader_review 가 2회 호출되었어야 함 (1회차 rework + 2회차 proceed)
    assert factory.leader_review_calls >= 2, \
        f"leader_review 가 {factory.leader_review_calls}회만 호출됨"


class BeOnlyReworkFactory:
    """leader_review 첫 호출에서 REWORK_TARGETS=be_dev 만 요구."""

    def __init__(self):
        self.leader_review_calls = 0
        self.be_dev_calls = 0
        self.fe_dev_calls = 0

    def __call__(self, model: str, system: str, user: str) -> str:
        is_leader_review = "BE 리뷰" in user and "FE 리뷰" in user
        if "QA 결과" in user:
            return "# Leader Final\nDecision: COMPLETED\n"

        if is_leader_review:
            self.leader_review_calls += 1
            if self.leader_review_calls == 1:
                return (
                    "CONTROL:\n"
                    "ROLE: leader_review\n"
                    "BE_REQUIRED: true\n"
                    "FE_REQUIRED: true\n"
                    "REWORK_REQUIRED: true\n"
                    "REWORK_TARGETS: be_dev\n"
                    "QA_ALLOWED: false\n"
                    "DECISION: REWORK_REQUIRED\n\n"
                    "# LR 1\n"
                )
            return (
                "CONTROL:\n"
                "ROLE: leader_review\n"
                "BE_REQUIRED: true\n"
                "FE_REQUIRED: true\n"
                "REWORK_REQUIRED: false\n"
                "REWORK_TARGETS: none\n"
                "QA_ALLOWED: true\n"
                "DECISION: COMPLETED\n\n"
                "# LR final\n"
            )

        if "리더 리뷰" not in user and "BE 결과" not in user and "리더 작업지시" not in user:
            return "# Leader\nBE_REQUIRED: true\nFE_REQUIRED: true\n"

        if "BE BASE" in (system or "") and "리더 작업지시" in user and "BE 작업 결과" not in user:
            self.be_dev_calls += 1
            return f"# BE Output v{self.be_dev_calls}\n"
        if "FE BASE" in (system or "") and "리더 작업지시" in user and "FE 작업 결과" not in user:
            self.fe_dev_calls += 1
            return f"# FE Output v{self.fe_dev_calls}\n"

        return "# Mock\nDecision: COMPLETED\n"


@pytest.mark.asyncio
async def test_rework_targets_be_only_preserves_fe(tmp_path: Path):
    plan_name = "rework_test"
    _make_plan_dir(tmp_path)
    # plan_backend.md / prompt_frontend.md 시그니처를 명확하게 만든다
    plans = tmp_path / "HeysoDiaryDocs" / "docs" / "plans" / plan_name
    (plans / "prompt_backend.md").write_text("# BE BASE\n", encoding="utf-8")
    (plans / "prompt_frontend.md").write_text("# FE BASE\n", encoding="utf-8")

    paths = resolve_plan_paths(plan_name, root=tmp_path)
    paths.ensure()

    factory = BeOnlyReworkFactory()
    mock = MockLlmClient(response_factory=factory)

    class FactoryRoutingClient(RoutingLlmClient):
        async def complete(self, *, model, system, user, on_delta=None, max_tokens=8192):
            return await mock.complete(
                model=model, system=system, user=user, on_delta=on_delta, max_tokens=max_tokens
            )

    llm = FactoryRoutingClient(dry_run=False)
    roles = build_role_configs(paths)
    ctx = NodeContext(
        roles=roles, llm=llm, plan_dir=paths.plan_dir,
        max_rework_passes=2, enable_tool_agents=False,
    )

    db = paths.runtime_dir / "ckpt2.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        graph = build_graph(ctx, checkpointer=saver)
        config = {"configurable": {"thread_id": "rework-be-only"}}
        state = initial_state(
            plan_name=plan_name, run_id="r1",
            plan_dir=paths.plan_dir, reports_dir=paths.reports_dir,
            runtime_dir=paths.runtime_dir,
            owner_directives="", plan_text="Rework Plan", dry_run=False,
        )
        async for _mode, _payload in graph.astream(
            state, config=config, stream_mode=["updates", "custom"]
        ):
            pass
        snap = (await graph.aget_state(config)).values

    # be_dev 는 2회, fe_dev 는 1회 호출됐어야 함
    assert factory.be_dev_calls == 2, f"be_dev calls = {factory.be_dev_calls}"
    assert factory.fe_dev_calls == 1, f"fe_dev calls = {factory.fe_dev_calls}"
    # FE 보고서는 v1(첫 실행 결과)이 보존되어야 한다
    assert "FE Output v1" in (snap.get("fe_dev_report") or "")
    # BE 는 v2 (rework 결과)
    assert "BE Output v2" in (snap.get("be_dev_report") or "")
