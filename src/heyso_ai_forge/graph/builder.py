"""LangGraph 그래프 빌더.

토폴로지:
    START → leader → (be_dev → be_reviewer) ‖ (fe_dev → fe_reviewer)
          → leader_review
              ├─ rework=True  → be_dev / fe_dev (loop)
              └─ rework=False → qa → leader_final → END

skip 처리: 미요구 BE/FE 도 노드 자체는 실행되며 결과만 ``SKIPPED`` 마커로
남긴다 — fan-in join 이 deadlock 되지 않도록.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes import (
    NodeContext,
    make_be_dev_node,
    make_be_reviewer_node,
    make_fe_dev_node,
    make_fe_reviewer_node,
    make_leader_final_node,
    make_leader_node,
    make_leader_review_node,
    make_qa_node,
)
from .routing import route_after_leader_review
from .state import CycleState


VALID_START_NODES = (
    "leader",
    "be_dev",
    "fe_dev",
    "be_reviewer",
    "fe_reviewer",
    "leader_review",
    "qa",
    "leader_final",
)


def build_graph(ctx: NodeContext, *, checkpointer=None, start_at: str = "leader"):
    if start_at not in VALID_START_NODES:
        raise ValueError(f"start_at must be one of {VALID_START_NODES}, got: {start_at}")
    g = StateGraph(CycleState)

    g.add_node("leader", make_leader_node(ctx))
    g.add_node("be_dev", make_be_dev_node(ctx))
    g.add_node("fe_dev", make_fe_dev_node(ctx))
    g.add_node("be_reviewer", make_be_reviewer_node(ctx))
    g.add_node("fe_reviewer", make_fe_reviewer_node(ctx))
    g.add_node("leader_review", make_leader_review_node(ctx))
    g.add_node("qa", make_qa_node(ctx))
    g.add_node("leader_final", make_leader_final_node(ctx))

    # start_at 지원: START → 지정 노드. 단, be_dev/fe_dev로 점프할 때는
    # fan-in(leader_review) 가 두 reviewer 모두 emit 되도록 양쪽 다 트리거해야 함.
    if start_at in ("be_dev", "fe_dev"):
        g.add_edge(START, "be_dev")
        g.add_edge(START, "fe_dev")
    elif start_at in ("be_reviewer", "fe_reviewer"):
        g.add_edge(START, "be_reviewer")
        g.add_edge(START, "fe_reviewer")
    else:
        g.add_edge(START, start_at)

    g.add_edge("leader", "be_dev")
    g.add_edge("leader", "fe_dev")
    g.add_edge("be_dev", "be_reviewer")
    g.add_edge("fe_dev", "fe_reviewer")
    # multi-source fan-in: 두 reviewer 모두 emit 해야 leader_review 가 실행됨
    g.add_edge(["be_reviewer", "fe_reviewer"], "leader_review")

    g.add_conditional_edges(
        "leader_review",
        route_after_leader_review,
        {"be_dev": "be_dev", "fe_dev": "fe_dev", "qa": "qa", "blocked": END},
    )

    g.add_edge("qa", "leader_final")
    g.add_edge("leader_final", END)

    return g.compile(checkpointer=checkpointer)
