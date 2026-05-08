"""Rich 기반 라이브 콘솔 진행 표시.

LangGraph custom stream 의 이벤트(``{"event":..., "node":..., ...}``)를
받아서 역할별 상태 테이블과 라인 로그를 갱신한다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.text import Text


@dataclass
class RoleProgress:
    role: str
    status: str = "pending"  # pending | running | done | skipped | failed
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    elapsed_sec: float = 0.0
    started_at: float | None = None


class ProgressMonitor:
    ROLES = (
        "leader",
        "be_dev",
        "fe_dev",
        "be_reviewer",
        "fe_reviewer",
        "leader_review",
        "qa",
        "leader_final",
    )

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self._roles: dict[str, RoleProgress] = {r: RoleProgress(role=r) for r in self.ROLES}
        self._live: Live | None = None
        self._last_status_line: str = ""
        self._delta_buffer: dict[str, int] = {r: 0 for r in self.ROLES}

    def __enter__(self) -> "ProgressMonitor":
        self._live = Live(
            self._render(),
            console=self.console,
            refresh_per_second=8,
            transient=False,
        )
        self._live.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        if self._live is not None:
            self._live.__exit__(*exc)

    def handle(self, event: dict) -> None:
        kind = event.get("event")
        node = event.get("node") or event.get("role")
        if not kind:
            return

        if kind == "node_start" and node in self._roles:
            r = self._roles[node]
            r.status = "running"
            r.started_at = time.perf_counter()
            self._set_status_line(f"[{_now()}] {node} ▶ 시작")
        elif kind == "llm_call_start" and node in self._roles:
            r = self._roles[node]
            r.model = event.get("model", "")
            self._set_status_line(f"[{_now()}] {node} ▶ {r.model} 호출 중…")
        elif kind == "agent_call_start" and node in self._roles:
            r = self._roles[node]
            r.model = event.get("model", "")
            self._set_status_line(f"[{_now()}] {node} ▶ {r.model} tool agent 실행 중")
        elif kind == "llm_delta" and node in self._roles:
            self._delta_buffer[node] = self._delta_buffer.get(node, 0) + len(event.get("text", ""))
        elif kind == "llm_call_done" and node in self._roles:
            r = self._roles[node]
            r.input_tokens = event.get("input_tokens", 0)
            r.output_tokens = event.get("output_tokens", 0)
            r.elapsed_sec = event.get("elapsed_sec", 0)
            self._set_status_line(
                f"[{_now()}] {node} ✓ in={r.input_tokens} out={r.output_tokens} "
                f"({r.elapsed_sec:.1f}s)"
            )
        elif kind == "agent_call_done" and node in self._roles:
            r = self._roles[node]
            r.tool_calls = event.get("tool_calls", 0)
            r.elapsed_sec = event.get("elapsed_sec", 0)
            self._set_status_line(
                f"[{_now()}] {node} ✓ tools={r.tool_calls} ({r.elapsed_sec:.1f}s)"
            )
        elif kind == "tool_call_start" and node in self._roles:
            r = self._roles[node]
            tool_name = event.get("tool", "")
            self._set_status_line(f"[{_now()}] {node} ▷ tool {tool_name}")
        elif kind == "tool_call_done" and node in self._roles:
            r = self._roles[node]
            r.tool_calls += 1
            tool_name = event.get("tool", "")
            err = event.get("error")
            suffix = f" error={err}" if err else ""
            self._set_status_line(
                f"[{_now()}] {node} ◁ tool {tool_name} ✓ (#{r.tool_calls}){suffix}"
            )
        elif kind == "git_artifacts_captured" and node in self._roles:
            self._set_status_line(f"[{_now()}] {node} ⎇ git artifacts captured")
        elif kind == "node_skipped" and node in self._roles:
            self._roles[node].status = "skipped"
            self._set_status_line(f"[{_now()}] {node} ↷ skipped")
        elif kind == "node_done" and node in self._roles:
            r = self._roles[node]
            if r.status != "skipped":
                r.status = "done"
                if r.started_at and not r.elapsed_sec:
                    r.elapsed_sec = time.perf_counter() - r.started_at
            extras = " ".join(f"{k}={v}" for k, v in event.items() if k not in ("event", "node"))
            self._set_status_line(f"[{_now()}] {node} ■ {extras}".rstrip())
        elif kind == "llm_error" and node in self._roles:
            self._roles[node].status = "failed"
            self._set_status_line(f"[{_now()}] {node} ✗ {event.get('error', '')}")

        if self._live is not None:
            self._live.update(self._render())

    def _set_status_line(self, line: str) -> None:
        self._last_status_line = line

    def _render(self):
        t = Table(title="HeysoAiForge — 사이클 진행", show_lines=False)
        t.add_column("역할", style="cyan", no_wrap=True)
        t.add_column("상태")
        t.add_column("모델", style="magenta")
        t.add_column("in", justify="right")
        t.add_column("out", justify="right")
        t.add_column("tools", justify="right")
        t.add_column("초", justify="right")

        status_styles = {
            "pending": "dim",
            "running": "yellow",
            "done": "green",
            "skipped": "blue",
            "failed": "red",
        }
        for r in self.ROLES:
            rp = self._roles[r]
            t.add_row(
                r,
                Text(rp.status, style=status_styles.get(rp.status, "")),
                rp.model,
                str(rp.input_tokens or "-"),
                str(rp.output_tokens or "-"),
                str(rp.tool_calls or "-"),
                f"{rp.elapsed_sec:.1f}" if rp.elapsed_sec else "-",
            )

        bottom = Text(self._last_status_line or "(대기 중)", style="dim")
        from rich.console import Group

        return Group(t, bottom)

    @property
    def role_progress(self) -> dict[str, RoleProgress]:
        return self._roles


def _now() -> str:
    return time.strftime("%H:%M:%S")
