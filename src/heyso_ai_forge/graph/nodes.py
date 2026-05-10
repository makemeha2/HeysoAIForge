"""각 역할 노드 구현.

설계 원칙:
- 모든 노드는 stop_requested 를 먼저 체크. True면 즉시 빈 업데이트 반환(graceful).
- BE/FE 가 미요구면 노드 안에서 `SKIPPED` 마커만 기록하고 LLM 호출 없이 종료
  → multi-source fan-in 이 정상 동작.
- 노드 안에서 ``get_stream_writer()`` 로 진행 이벤트 emit (노드 시작/모델 호출/완료/에러).
- 보고서는 reports/ 디렉터리에 즉시 파일로 쓰고, state 에도 텍스트를 담는다
  (재개 / 부분 summary 작성에 둘 다 필요).
"""
from __future__ import annotations

import time
from pathlib import Path
import re

from langgraph.config import get_stream_writer

from ..agents.dev_agent import build_dev_agent
from ..config import RoleConfig, RoleName
from ..git_capture import capture_git_artifacts
from ..llm.client import LlmResult, RoutingLlmClient
from ..prompts import build_prompt
from ..reports import parse_report_directives
from .state import CycleState, RoleRunRecord


class NodeContext:
    """그래프 빌드시 노드에 주입할 의존성 묶음."""

    def __init__(
        self,
        *,
        roles: dict[RoleName, RoleConfig],
        llm: RoutingLlmClient,
        plan_dir: Path,
        max_rework_passes: int = 1,
        enable_tool_agents: bool = True,
    ) -> None:
        self.roles = roles
        self.llm = llm
        self.plan_dir = plan_dir
        self.max_rework_passes = max_rework_passes
        self.enable_tool_agents = enable_tool_agents


# -- 공통 유틸 ----------------------------------------------------------------

def _stop_check(state: CycleState) -> bool:
    return bool(state.get("stop_requested"))


def _emit(event: str, **kw):
    try:
        w = get_stream_writer()
    except Exception:
        return
    try:
        w({"event": event, **kw})
    except Exception:
        pass


def _logs_dir(state: CycleState) -> Path | None:
    runtime = state.get("runtime_dir")
    if not runtime:
        return None
    p = Path(runtime) / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _tasks_dir(state: CycleState) -> Path | None:
    runtime = state.get("runtime_dir")
    if not runtime:
        return None
    run_id = state.get("run_id") or "run"
    p = Path(runtime) / "tasks" / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def _task_path(state: CycleState, filename: str) -> Path | None:
    tasks = _tasks_dir(state)
    if tasks is None:
        return None
    return tasks / filename


def _read_task(state: CycleState, filename: str) -> str | None:
    path = _task_path(state, filename)
    if path and path.exists():
        return path.read_text(encoding="utf-8", errors="replace").strip()
    return None


def _extract_fenced_task(text: str, filename: str) -> str | None:
    marker = re.escape(filename)
    pattern = re.compile(
        rf"(?is)(?:^|\n).*?{marker}.*?\n```(?:markdown|md)?\s*\n(.*?)\n```"
    )
    match = pattern.search(text or "")
    if match:
        return match.group(1).strip() + "\n"
    return None


def _save_task_documents(state: CycleState, text: str, filenames: tuple[str, ...]) -> list[str]:
    saved: list[str] = []
    for filename in filenames:
        content = _extract_fenced_task(text, filename)
        path = _task_path(state, filename)
        if content and path:
            path.write_text(content, encoding="utf-8")
            saved.append(filename)
    return saved


def _write_stdin_log(state: CycleState, role: RoleName, system: str, user: str) -> None:
    logs = _logs_dir(state)
    if logs is None:
        return
    run_id = state.get("run_id") or "run"
    path = logs / f"{role}.{run_id}.stdin.txt"
    try:
        path.write_text(
            f"# system\n{system}\n\n# user\n{user}\n", encoding="utf-8"
        )
    except Exception:
        pass


def _write_out_log(state: CycleState, role: RoleName, text: str) -> None:
    logs = _logs_dir(state)
    if logs is None:
        return
    run_id = state.get("run_id") or "run"
    path = logs / f"{role}.{run_id}.out.log"
    try:
        path.write_text(text, encoding="utf-8")
    except Exception:
        pass


def _write_failure_report(rc: RoleConfig, role: RoleName, exc: Exception, elapsed: float) -> str:
    text = (
        f"# {role} 실행 실패\n\n"
        f"- error: {exc}\n"
        f"- elapsed_sec: {elapsed:.2f}\n"
    )
    rc.report_path.parent.mkdir(parents=True, exist_ok=True)
    rc.report_path.write_text(text, encoding="utf-8")
    return text


async def _run_role(
    *,
    ctx: NodeContext,
    role: RoleName,
    user_message: str,
    state: CycleState,
) -> tuple[str, RoleRunRecord]:
    """역할 프롬프트 빌드 → LLM 호출 → 보고서 파일 저장."""
    rc = ctx.roles[role]
    system_prompt = build_prompt(
        rc, ctx.plan_dir, owner_directives=state.get("owner_directives", "")
    )
    _write_stdin_log(state, role, system_prompt, user_message)

    _emit("llm_call_start", role=role, model=rc.model, provider=rc.provider)
    started = time.perf_counter()
    try:
        result: LlmResult = await ctx.llm.complete(
            model=rc.model,
            system=system_prompt,
            user=user_message,
            on_delta=lambda d: _emit("llm_delta", role=role, text=d),
        )
    except Exception as exc:
        elapsed = time.perf_counter() - started
        failure_text = _write_failure_report(rc, role, exc, elapsed)
        _write_out_log(state, role, failure_text)
        _emit("llm_error", role=role, error=str(exc))
        record: RoleRunRecord = {
            "role": role,
            "model": rc.model,
            "provider": rc.provider,
            "status": "failed",
            "input_tokens": 0,
            "output_tokens": 0,
            "elapsed_sec": elapsed,
            "error": str(exc),
        }
        return failure_text, record

    rc.report_path.parent.mkdir(parents=True, exist_ok=True)
    rc.report_path.write_text(result.text, encoding="utf-8")
    _write_out_log(state, role, result.text)
    _emit(
        "llm_call_done",
        role=role,
        model=rc.model,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        elapsed_sec=round(result.elapsed_sec, 2),
    )
    record = {
        "role": role,
        "model": rc.model,
        "provider": rc.provider,
        "status": "done",
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "elapsed_sec": result.elapsed_sec,
    }
    return result.text, record


def _skip_record(role: RoleName, model: str, provider: str) -> RoleRunRecord:
    return {
        "role": role,
        "model": model,
        "provider": provider,
        "status": "skipped",
        "input_tokens": 0,
        "output_tokens": 0,
        "elapsed_sec": 0.0,
    }


def _message_content(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content or "")


def _count_tool_calls(messages: list) -> int:
    total = 0
    for msg in messages:
        calls = getattr(msg, "tool_calls", None)
        if calls:
            total += len(calls)
            continue
        if getattr(msg, "type", "") == "tool":
            total += 1
    return total


def _extract_token_usage(messages: list) -> tuple[int | None, int | None]:
    input_tokens = 0
    output_tokens = 0
    found = False

    for msg in messages:
        usage = getattr(msg, "usage_metadata", None)
        if isinstance(usage, dict):
            in_value = usage.get("input_tokens")
            out_value = usage.get("output_tokens")
            if in_value is not None or out_value is not None:
                input_tokens += int(in_value or 0)
                output_tokens += int(out_value or 0)
                found = True

        response_metadata = getattr(msg, "response_metadata", None)
        if isinstance(response_metadata, dict):
            token_usage = response_metadata.get("token_usage") or response_metadata.get("usage")
            if isinstance(token_usage, dict):
                in_value = (
                    token_usage.get("prompt_tokens")
                    or token_usage.get("input_tokens")
                    or token_usage.get("promptTokens")
                )
                out_value = (
                    token_usage.get("completion_tokens")
                    or token_usage.get("output_tokens")
                    or token_usage.get("completionTokens")
                )
                if in_value is not None or out_value is not None:
                    input_tokens += int(in_value or 0)
                    output_tokens += int(out_value or 0)
                    found = True

    if not found:
        return None, None
    return input_tokens, output_tokens


async def _run_dev_agent_role(
    *,
    ctx: NodeContext,
    role: RoleName,
    user_message: str,
    state: CycleState,
) -> tuple[str, RoleRunRecord]:
    """Run a sandboxed tool-calling agent and capture git artifacts."""
    rc = ctx.roles[role]
    system_prompt = build_prompt(
        rc, ctx.plan_dir, owner_directives=state.get("owner_directives", "")
    )
    _write_stdin_log(state, role, system_prompt, user_message)
    _emit("agent_call_start", role=role, model=rc.model, provider=rc.provider)
    started = time.perf_counter()
    try:
        agent = build_dev_agent(rc, role=role, system_prompt=system_prompt)
        result = await agent.ainvoke(
            {"messages": [("user", user_message)]},
            {"recursion_limit": 80},
        )
        messages = list(result.get("messages", []))
        text = _message_content(messages[-1]) if messages else ""
        tool_calls = _count_tool_calls(messages)
        input_tokens, output_tokens = _extract_token_usage(messages)
        diff_path, changed_path = capture_git_artifacts(rc)
        if diff_path or changed_path:
            _emit(
                "git_artifacts_captured",
                role=role,
                diff_path=str(diff_path or ""),
                changed_files_path=str(changed_path or ""),
            )
    except Exception as exc:
        elapsed = time.perf_counter() - started
        failure_text = _write_failure_report(rc, role, exc, elapsed)
        _write_out_log(state, role, failure_text)
        _emit("llm_error", role=role, error=str(exc))
        record: RoleRunRecord = {
            "role": role,
            "model": rc.model,
            "provider": rc.provider,
            "status": "failed",
            "input_tokens": 0,
            "output_tokens": 0,
            "elapsed_sec": elapsed,
            "tool_calls": 0,
            "error": str(exc),
        }
        return failure_text, record

    rc.report_path.parent.mkdir(parents=True, exist_ok=True)
    rc.report_path.write_text(text, encoding="utf-8")
    _write_out_log(state, role, text)
    elapsed = time.perf_counter() - started
    _emit(
        "agent_call_done",
        role=role,
        model=rc.model,
        elapsed_sec=round(elapsed, 2),
        tool_calls=tool_calls,
    )
    record = {
        "role": role,
        "model": rc.model,
        "provider": rc.provider,
        "status": "done",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "elapsed_sec": elapsed,
        "tool_calls": tool_calls,
        "token_usage_unknown": input_tokens is None or output_tokens is None,
    }
    return text, record


def _add_report_or_skip(parts: list[str], label: str, key: str, state: CycleState) -> None:
    v = state.get(key)
    if v == "SKIPPED":
        parts.append(f"{label}: SKIPPED")
    elif v:
        parts.append(f"## {label}\n{v}")


def _build_user_message(state: CycleState, role: RoleName) -> str:
    """각 역할에 전달할 user 메시지(컨텍스트). plan_text + 선행 보고서들."""
    parts: list[str] = []
    plan_text = state.get("plan_text") or ""
    if plan_text:
        parts.append(f"## plan.md\n{plan_text}")

    def add(label: str, key: str) -> None:
        v = state.get(key)
        if v:
            parts.append(f"## {label}\n{v}")

    if role == "be_dev":
        task = _read_task(
            state,
            "task_be_fix.md" if state.get("rework_required") else "task_be.md",
        )
        if task:
            parts.append(f"## BE 작업지시\n{task}")
        else:
            add("리더 작업지시(leader_report)", "leader_report")
    elif role == "fe_dev":
        task = _read_task(
            state,
            "task_fe_fix.md" if state.get("rework_required") else "task_fe.md",
        )
        if task:
            parts.append(f"## FE 작업지시\n{task}")
        else:
            add("리더 작업지시(leader_report)", "leader_report")
    elif role == "be_reviewer":
        task = _read_task(state, "task_be_fix.md" if state.get("rework_required") else "task_be.md")
        if task:
            parts.append(f"## BE 작업지시\n{task}")
        else:
            add("리더 작업지시", "leader_report")
        add("BE 작업 결과(be_dev_report)", "be_dev_report")
    elif role == "fe_reviewer":
        task = _read_task(state, "task_fe_fix.md" if state.get("rework_required") else "task_fe.md")
        if task:
            parts.append(f"## FE 작업지시\n{task}")
        else:
            add("리더 작업지시", "leader_report")
        add("FE 작업 결과(fe_dev_report)", "fe_dev_report")
    elif role == "leader_review":
        add("리더 작업지시", "leader_report")
        _add_report_or_skip(parts, "BE 결과", "be_dev_report", state)
        _add_report_or_skip(parts, "FE 결과", "fe_dev_report", state)
        _add_report_or_skip(parts, "BE 리뷰", "be_reviewer_report", state)
        _add_report_or_skip(parts, "FE 리뷰", "fe_reviewer_report", state)
    elif role == "qa":
        add("리더 작업지시", "leader_report")
        _add_report_or_skip(parts, "BE 결과", "be_dev_report", state)
        _add_report_or_skip(parts, "FE 결과", "fe_dev_report", state)
        add("리더 리뷰", "leader_review_report")
    elif role == "leader_final":
        add("리더 작업지시", "leader_report")
        _add_report_or_skip(parts, "BE 결과", "be_dev_report", state)
        _add_report_or_skip(parts, "FE 결과", "fe_dev_report", state)
        _add_report_or_skip(parts, "BE 리뷰", "be_reviewer_report", state)
        _add_report_or_skip(parts, "FE 리뷰", "fe_reviewer_report", state)
        add("리더 리뷰", "leader_review_report")
        add("QA 결과", "qa_report")

    return "\n\n".join(parts) if parts else "(컨텍스트 없음)"


def _append_diff_context(ctx: NodeContext, role: RoleName, message: str) -> str:
    dev_role: RoleName | None = None
    if role == "be_reviewer":
        dev_role = "be_dev"
    elif role == "fe_reviewer":
        dev_role = "fe_dev"
    if dev_role is None:
        return message

    diff_path = ctx.roles[dev_role].diff_path
    changed_path = ctx.roles[dev_role].changed_files_path
    sections: list[str] = [message]
    if changed_path and changed_path.exists():
        changed = changed_path.read_text(encoding="utf-8", errors="replace").strip()
        sections.append(f"## 실제 변경 파일 목록\n```text\n{changed or '(변경 파일 없음)'}\n```")
    if diff_path and diff_path.exists():
        diff = diff_path.read_text(encoding="utf-8", errors="replace")
        if len(diff) > 120_000:
            diff = diff[:120_000] + "\n\n... (diff truncated) ..."
        sections.append(f"## 실제 변경(diff)\n```diff\n{diff or '(diff 없음)'}\n```")
    return "\n\n".join(sections)


# -- 노드 --------------------------------------------------------------------

def make_leader_node(ctx: NodeContext):
    async def leader_node(state: CycleState) -> dict:
        if _stop_check(state):
            return {}
        _emit("node_start", node="leader")
        msg = _build_user_message(state, "leader")
        text, record = await _run_role(ctx=ctx, role="leader", user_message=msg, state=state)
        saved_tasks = _save_task_documents(state, text, ("task_be.md", "task_fe.md"))
        d = parse_report_directives(text)
        _emit(
            "node_done",
            node="leader",
            be_required=d.be_required,
            fe_required=d.fe_required,
            saved_tasks=",".join(saved_tasks),
        )
        return {
            "leader_report": text,
            "be_required": bool(d.be_required) if d.be_required is not None else True,
            "fe_required": bool(d.fe_required) if d.fe_required is not None else True,
            "role_runs": [record],
        }

    return leader_node


def _write_skipped(ctx: NodeContext, role: RoleName) -> None:
    rc = ctx.roles[role]
    rc.report_path.parent.mkdir(parents=True, exist_ok=True)
    rc.report_path.write_text("SKIPPED", encoding="utf-8")


def _make_dev_node(ctx: NodeContext, role: RoleName, required_key: str, report_key: str):
    async def dev_node(state: CycleState) -> dict:
        if _stop_check(state):
            return {}
        _emit("node_start", node=role)
        if not state.get(required_key):
            rc = ctx.roles[role]
            _write_skipped(ctx, role)
            _emit("node_skipped", node=role)
            return {report_key: "SKIPPED", "role_runs": [_skip_record(role, rc.model, rc.provider)]}

        targets = state.get("rework_targets") or []
        if state.get("rework_required") and targets and role not in targets:
            rc = ctx.roles[role]
            existing = state.get(report_key) or ""
            _emit("node_skipped", node=role, reason="rework_not_targeted")
            return {report_key: existing, "role_runs": [_skip_record(role, rc.model, rc.provider)]}

        msg = _build_user_message(state, role)
        if state.get("dry_run") or not ctx.enable_tool_agents:
            text, record = await _run_role(ctx=ctx, role=role, user_message=msg, state=state)
        else:
            text, record = await _run_dev_agent_role(
                ctx=ctx, role=role, user_message=msg, state=state
            )
        _emit("node_done", node=role)
        return {
            report_key: text,
            "role_runs": [record],
            "tool_calls_used": record.get("tool_calls", 0) or 0,
        }

    return dev_node


def make_be_dev_node(ctx: NodeContext):
    return _make_dev_node(ctx, "be_dev", "be_required", "be_dev_report")


def make_fe_dev_node(ctx: NodeContext):
    return _make_dev_node(ctx, "fe_dev", "fe_required", "fe_dev_report")


def _make_reviewer_node(
    ctx: NodeContext,
    role: RoleName,
    upstream_report_key: str,
    report_key: str,
):
    async def reviewer_node(state: CycleState) -> dict:
        if _stop_check(state):
            return {}
        _emit("node_start", node=role)
        upstream = state.get(upstream_report_key)
        if not upstream or upstream == "SKIPPED":
            rc = ctx.roles[role]
            _write_skipped(ctx, role)
            _emit("node_skipped", node=role)
            return {report_key: "SKIPPED", "role_runs": [_skip_record(role, rc.model, rc.provider)]}

        msg = _append_diff_context(ctx, role, _build_user_message(state, role))
        text, record = await _run_role(ctx=ctx, role=role, user_message=msg, state=state)
        _emit("node_done", node=role)
        return {report_key: text, "role_runs": [record]}

    return reviewer_node


def make_be_reviewer_node(ctx: NodeContext):
    return _make_reviewer_node(ctx, "be_reviewer", "be_dev_report", "be_reviewer_report")


def make_fe_reviewer_node(ctx: NodeContext):
    return _make_reviewer_node(ctx, "fe_reviewer", "fe_dev_report", "fe_reviewer_report")


def make_leader_review_node(ctx: NodeContext):
    async def leader_review_node(state: CycleState) -> dict:
        if _stop_check(state):
            return {}
        _emit("node_start", node="leader_review")
        msg = _build_user_message(state, "leader_review")
        text, record = await _run_role(
            ctx=ctx, role="leader_review", user_message=msg, state=state
        )
        saved_tasks = _save_task_documents(state, text, ("task_be_fix.md", "task_fe_fix.md"))
        d = parse_report_directives(text)
        rework = bool(d.rework_required)
        targets = d.rework_targets or []
        passes = state.get("rework_passes_used", 0)
        # rework 한도 체크
        can_rework = passes < ctx.max_rework_passes
        blocked_reason = ""
        if rework and not targets:
            blocked_reason = "REWORK_REQUIRED is true but REWORK_TARGETS is empty"
        elif rework and not can_rework:
            blocked_reason = "max rework passes exhausted"
        elif not rework and d.qa_allowed is not True:
            blocked_reason = "QA_ALLOWED is not true"
        if saved_tasks and not rework:
            blocked_reason = blocked_reason or "fix task was generated without REWORK_REQUIRED true"
        _emit(
            "node_done",
            node="leader_review",
            rework_required=rework,
            rework_targets=targets,
            qa_allowed=d.qa_allowed,
            passes_used=passes,
            can_rework=can_rework,
            blocked_reason=blocked_reason,
            saved_tasks=",".join(saved_tasks),
        )
        return {
            "leader_review_report": text,
            "rework_required": rework and can_rework and not blocked_reason,
            "rework_targets": targets,
            "qa_allowed": d.qa_allowed is True and not rework and not blocked_reason,
            "blocked_reason": blocked_reason,
            "final_decision": "BLOCKED" if blocked_reason else "",
            "rework_passes_used": passes + (1 if rework and can_rework else 0),
            "role_runs": [record],
        }

    return leader_review_node


def make_qa_node(ctx: NodeContext):
    async def qa_node(state: CycleState) -> dict:
        if _stop_check(state):
            return {}
        if not state.get("qa_allowed"):
            rc = ctx.roles["qa"]
            _write_skipped(ctx, "qa")
            _emit("node_skipped", node="qa", reason="qa_not_allowed")
            return {"qa_report": "SKIPPED", "role_runs": [_skip_record("qa", rc.model, rc.provider)]}
        _emit("node_start", node="qa")
        msg = _build_user_message(state, "qa")
        text, record = await _run_role(ctx=ctx, role="qa", user_message=msg, state=state)
        _emit("node_done", node="qa")
        return {"qa_report": text, "role_runs": [record]}

    return qa_node


def make_leader_final_node(ctx: NodeContext):
    async def leader_final_node(state: CycleState) -> dict:
        if _stop_check(state):
            return {}
        _emit("node_start", node="leader_final")
        msg = _build_user_message(state, "leader_final")
        text, record = await _run_role(
            ctx=ctx, role="leader_final", user_message=msg, state=state
        )
        d = parse_report_directives(text)
        decision = d.decision or "COMPLETED"
        _emit("node_done", node="leader_final", decision=decision)
        return {
            "leader_final_report": text,
            "final_decision": decision,
            "role_runs": [record],
        }

    return leader_final_node
