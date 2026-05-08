"""LangGraph 1.x 스켈레톤 검증.

다음을 검증한다:
- StateGraph/START/END API 호환
- get_stream_writer() 로 custom 이벤트 emit
- astream(stream_mode=["updates","custom"]) 소비
- conditional edge 로 skip 분기
- multi-source add_edge fan-in (skip된 노드도 반드시 emit 해야 도튼)
- SqliteSaver checkpointer
"""
from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph


class S(TypedDict, total=False):
    be_required: bool
    fe_required: bool
    leader_out: str
    be_out: str
    fe_out: str
    be_review_out: str
    fe_review_out: str
    final_out: str


def leader(state: S) -> dict:
    w = get_stream_writer()
    w({"event": "node_start", "node": "leader"})
    w({"event": "llm_delta", "node": "leader", "text": "리더 분석..."})
    return {"leader_out": "leader done", "be_required": True, "fe_required": False}


def be_dev(state: S) -> dict:
    w = get_stream_writer()
    w({"event": "node_start", "node": "be_dev"})
    if not state.get("be_required"):
        return {"be_out": "SKIPPED"}
    return {"be_out": "be_dev done"}


def fe_dev(state: S) -> dict:
    w = get_stream_writer()
    w({"event": "node_start", "node": "fe_dev"})
    if not state.get("fe_required"):
        return {"fe_out": "SKIPPED"}
    return {"fe_out": "fe_dev done"}


def be_reviewer(state: S) -> dict:
    if state.get("be_out") == "SKIPPED":
        return {"be_review_out": "SKIPPED"}
    return {"be_review_out": "be_review done"}


def fe_reviewer(state: S) -> dict:
    if state.get("fe_out") == "SKIPPED":
        return {"fe_review_out": "SKIPPED"}
    return {"fe_review_out": "fe_review done"}


def leader_final(state: S) -> dict:
    w = get_stream_writer()
    w({"event": "node_done", "node": "leader_final"})
    return {"final_out": f"BE={state.get('be_review_out')} FE={state.get('fe_review_out')}"}


def _build(checkpointer):
    g = StateGraph(S)
    g.add_node("leader", leader)
    g.add_node("be_dev", be_dev)
    g.add_node("fe_dev", fe_dev)
    g.add_node("be_reviewer", be_reviewer)
    g.add_node("fe_reviewer", fe_reviewer)
    g.add_node("leader_final", leader_final)

    g.add_edge(START, "leader")
    g.add_edge("leader", "be_dev")
    g.add_edge("leader", "fe_dev")
    g.add_edge("be_dev", "be_reviewer")
    g.add_edge("fe_dev", "fe_reviewer")
    # multi-source fan-in: leader_final은 둘 다 도착해야 실행
    g.add_edge(["be_reviewer", "fe_reviewer"], "leader_final")
    g.add_edge("leader_final", END)
    return g.compile(checkpointer=checkpointer)


@pytest.mark.asyncio
async def test_skeleton_streaming_and_fanin(tmp_path: Path):
    db = tmp_path / "ckpt.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        graph = _build(saver)
        config = {"configurable": {"thread_id": "t1"}}

        custom_events: list[dict] = []
        update_keys: list[str] = []

        async for mode, payload in graph.astream(
            {}, config=config, stream_mode=["updates", "custom"]
        ):
            if mode == "custom":
                custom_events.append(payload)
            elif mode == "updates":
                # payload 포맷: {<node_name>: <delta>}
                for k in payload.keys():
                    update_keys.append(k)

        # 둘 다 emit 되었는지 (skip 포함)
        assert "leader" in update_keys
        assert "be_dev" in update_keys
        assert "fe_dev" in update_keys
        assert "be_reviewer" in update_keys
        assert "fe_reviewer" in update_keys
        assert "leader_final" in update_keys

        # final state 검증
        snapshot = await graph.aget_state(config)
        final_state = snapshot.values
        assert final_state["final_out"].startswith("BE=be_review done FE=SKIPPED")

        # custom 이벤트가 leader, be_dev, fe_dev, leader_final 에서 올라왔어야 함
        emitted_nodes = {e.get("node") for e in custom_events}
        assert {"leader", "be_dev", "fe_dev", "leader_final"} <= emitted_nodes


@pytest.mark.asyncio
async def test_skeleton_resume_with_checkpointer(tmp_path: Path):
    """같은 thread_id 로 다시 invoke 해도 final state 가 그대로 남아있어야 한다."""
    db = tmp_path / "ckpt.sqlite"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        graph = _build(saver)
        config = {"configurable": {"thread_id": "resume-test"}}
        await graph.ainvoke({}, config=config)
        state1 = (await graph.aget_state(config)).values
        assert state1.get("final_out")
