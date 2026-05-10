"""조건부 라우팅.

leader_review 가 rework 를 요구하면 BE/FE 체인을 다시 돌리고
(이미 SKIPPED인 쪽은 dev 노드 안에서 다시 SKIPPED 처리됨),
아니면 qa 로 진행한다.
"""
from __future__ import annotations

from .state import CycleState


def route_after_leader_review(state: CycleState):
    if state.get("blocked_reason"):
        return "blocked"
    if state.get("rework_required"):
        return ["be_dev", "fe_dev"]
    if state.get("qa_allowed"):
        return "qa"
    return "blocked"
