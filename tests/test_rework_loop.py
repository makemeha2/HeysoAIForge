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
        # system 첫 5줄에서 역할 힌트 추정
        hint = ""
        for line in (system or "").splitlines()[:10]:
            if "backend" in line.lower() or "be_dev" in line.lower() or "prompt_backend" in line.lower():
                hint = "be_dev"
                break
            if "frontend" in line.lower() or "fe_dev" in line.lower() or "prompt_frontend" in line.lower():
                hint = "fe_dev"
                break
            if "reviewer" in line.lower() or "be_reviewer" in line.lower():
                hint = "reviewer"
                break
            if "qa" in line.lower() or "prompt_qa" in line.lower():
                hint = "qa"
                break

        # leader_review 여부는 user 컨텍스트로 구분
        is_leader_review = "리더 리뷰" in user or "BE 리뷰" in user or "FE 리뷰" in user

        if is_leader_review:
            self.leader_review_calls += 1
            if self.leader_review_calls == 1:
                return (
                    "# Leader Review (1st pass)\n"
                    "REWORK_REQUIRED: true\n"
                    "REWORK_TARGETS: be_dev, fe_dev\n"
                )
            return (
                "# Leader Review (final)\n"
                "REWORK_REQUIRED: false\n"
                "Decision: COMPLETED\n"
                "BE_REQUIRED: true\n"
                "FE_REQUIRED: true\n"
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
        f"fe_dev_report was SKIPPED."
    assert snap.get("be_reviewer_report") not in (None, "SKIPPED")
    assert snap.get("fe_reviewer_report") not in (None, "SKIPPED")

    # rework 가 적어도 1회 발생했음
    assert snap.get("rework_passes_used", 0) >= 1, "rework loop 가 실행되지 않았습니다."

    # 최종 결정이 있어야 함
    assert snap.get("final_decision") == "COMPLETED"

    # leader_review 가 2회 호출되었어야 함 (1회차 rework + 2회차 proceed)
    assert factory.leader_review_calls >= 2, \
        f"leader_review 가 {factory.leader_review_calls}회만 호출됨"
