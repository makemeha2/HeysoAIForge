"""CLI 진입점 (typer).

명령:
* ``heyso-forge run --plan <name>`` — 사이클 실행
* ``heyso-forge stop --plan <name>`` — sentinel 파일 생성하여 graceful 중단
* ``heyso-forge clear-stop --plan <name>`` — sentinel 제거
"""
from __future__ import annotations

import asyncio
import io
import sys
import time

# Windows 콘솔(cp949)에서 한글/유니코드 출력이 깨지는 것을 방지
if sys.platform == "win32":
    for stream_name in ("stdout", "stderr"):
        s = getattr(sys, stream_name)
        if hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8")
            except Exception:
                pass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from rich.console import Console

from .config import ModelOverrides, build_role_configs
from .graph.builder import VALID_START_NODES, build_graph
from .graph.nodes import NodeContext
from .llm.client import RoutingLlmClient
from .owner import extract_owner_directives_from_files
from .paths import resolve_plan_paths
from .progress import ProgressMonitor
from .reports import parse_report_directives
from .state_loader import load_existing_state
from .stop import StopController
from .summary import write_cycle_summary

app = typer.Typer(add_completion=False, help="HeysoAiForge — multi-agent orchestrator")
console = Console()


@app.command()
def run(
    plan: str = typer.Option(..., "--plan", help="plan 디렉터리 이름"),
    start_at: str = typer.Option(
        "leader", "--start-at", help=f"시작 노드: {VALID_START_NODES}"
    ),
    leader_model: Optional[str] = typer.Option(None, "--leader-model"),
    be_model: Optional[str] = typer.Option(None, "--be-model"),
    fe_model: Optional[str] = typer.Option(None, "--fe-model"),
    be_reviewer_model: Optional[str] = typer.Option(None, "--be-reviewer-model"),
    fe_reviewer_model: Optional[str] = typer.Option(None, "--fe-reviewer-model"),
    leader_review_model: Optional[str] = typer.Option(None, "--leader-review-model"),
    qa_model: Optional[str] = typer.Option(None, "--qa-model"),
    leader_final_model: Optional[str] = typer.Option(None, "--leader-final-model"),
    dry_run: bool = typer.Option(False, "--dry-run", help="LLM 호출 없이 mock 응답으로 사이클 진행"),
    max_rework_passes: int = typer.Option(1, "--max-rework", min=0, max=5),
    root: Optional[Path] = typer.Option(None, "--root", help="HeysoDiary 루트(기본: 자동 추정)"),
):
    """사이클 실행."""
    asyncio.run(
        _run_cycle(
            plan=plan,
            start_at=start_at,
            overrides=ModelOverrides(
                leader=leader_model,
                be_dev=be_model,
                fe_dev=fe_model,
                be_reviewer=be_reviewer_model,
                fe_reviewer=fe_reviewer_model,
                leader_review=leader_review_model,
                qa=qa_model,
                leader_final=leader_final_model,
            ),
            dry_run=dry_run,
            max_rework_passes=max_rework_passes,
            root=root,
        )
    )


async def _run_cycle(
    *,
    plan: str,
    start_at: str,
    overrides: ModelOverrides,
    dry_run: bool,
    max_rework_passes: int,
    root: Path | None,
):
    paths = resolve_plan_paths(plan, root=root)
    if not paths.plan_dir.exists():
        console.print(f"[red]plan 디렉터리가 없습니다: {paths.plan_dir}")
        raise typer.Exit(2)
    paths.ensure()

    plan_md = paths.plan_dir / "plan.md"
    plan_text = plan_md.read_text(encoding="utf-8") if plan_md.exists() else ""
    owner_directives = extract_owner_directives_from_files(plan_md)

    run_id = time.strftime("%y%m%d_%H%M%S")
    started_at = datetime.now(timezone.utc)

    roles = build_role_configs(paths, overrides=overrides)
    llm = RoutingLlmClient(dry_run=dry_run)
    ctx = NodeContext(
        roles=roles, llm=llm, plan_dir=paths.plan_dir, max_rework_passes=max_rework_passes
    )

    sentinel = paths.runtime_dir / "STOP"
    StopController.clear_sentinel(sentinel)
    stopper = StopController(sentinel_path=sentinel)
    stopper.install_signal_handlers()
    stopper.start_sentinel_watcher()

    initial = load_existing_state(
        paths=paths,
        plan_name=plan,
        run_id=run_id,
        start_at=start_at,
        owner_directives=owner_directives,
        plan_text=plan_text,
        dry_run=dry_run,
    )

    db = paths.runtime_dir / "langgraph_checkpoint.sqlite"
    final_state: dict = dict(initial)

    console.print(
        f"[bold cyan]HeysoAiForge[/] plan=[bold]{plan}[/] start_at=[bold]{start_at}[/] "
        f"dry_run=[bold]{dry_run}[/]"
    )

    try:
        async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
            graph = build_graph(ctx, checkpointer=saver, start_at=start_at)
            config = {"configurable": {"thread_id": f"{plan}:{run_id}"}}

            stop_injected = False
            with ProgressMonitor(console=console) as monitor:
                async for mode, payload in graph.astream(
                    initial, config=config, stream_mode=["updates", "custom"]
                ):
                    if mode == "custom" and isinstance(payload, dict):
                        monitor.handle(payload)
                    if stopper.is_stopped() and not stop_injected:
                        stop_injected = True
                        await graph.aupdate_state(config, {"stop_requested": True})

                final_state = (await graph.aget_state(config)).values or final_state
    finally:
        await stopper.shutdown()

    finished_at = datetime.now(timezone.utc)
    md_path, json_path = write_cycle_summary(
        state=final_state,  # type: ignore[arg-type]
        paths=paths,
        started_at=started_at,
        finished_at=finished_at,
    )

    console.print()
    console.print(f"[green]✓ summary.md:[/] {md_path}")
    console.print(f"[green]✓ summary.json:[/] {json_path}")
    decision = final_state.get("final_decision") or "(미정)"
    console.print(f"[bold]Decision:[/] {decision}")
    if final_state.get("stop_requested"):
        console.print("[yellow]⚠ stop_requested=True (graceful 중단)")


@app.command()
def stop(
    plan: str = typer.Option(..., "--plan"),
    root: Optional[Path] = typer.Option(None, "--root"),
):
    """sentinel 파일을 생성해 진행 중 사이클을 graceful 중단한다."""
    paths = resolve_plan_paths(plan, root=root)
    sentinel = paths.runtime_dir / "STOP"
    StopController.write_sentinel(sentinel)
    console.print(f"[yellow]STOP sentinel 생성: {sentinel}")


@app.command("clear-stop")
def clear_stop(
    plan: str = typer.Option(..., "--plan"),
    root: Optional[Path] = typer.Option(None, "--root"),
):
    paths = resolve_plan_paths(plan, root=root)
    sentinel = paths.runtime_dir / "STOP"
    StopController.clear_sentinel(sentinel)
    console.print(f"[green]STOP sentinel 제거: {sentinel}")


@app.command("inspect-decision")
def inspect_decision(
    plan: str = typer.Option(..., "--plan"),
    root: Optional[Path] = typer.Option(None, "--root"),
):
    """leader_final_report.md 의 Decision 헤더만 빠르게 출력."""
    paths = resolve_plan_paths(plan, root=root)
    rpt = paths.reports_dir / "leader_final_report.md"
    if not rpt.exists():
        console.print(f"[red]리포트 없음: {rpt}")
        raise typer.Exit(2)
    d = parse_report_directives(rpt.read_text(encoding="utf-8"))
    console.print(f"Decision: [bold]{d.decision or '(없음)'}")


if __name__ == "__main__":
    app()
