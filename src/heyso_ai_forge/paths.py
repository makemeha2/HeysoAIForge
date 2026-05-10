"""Plan-name based path resolution.

Mirrors the layout from agent-common.ps1 ``Get-AgentPlanConfig`` so that
output artifacts stay backwards compatible with the PowerShell tooling.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PlanPaths:
    plan_name: str
    root: Path
    docs: Path
    plans: Path
    plan_dir: Path
    reports_dir: Path
    runtime_dir: Path
    status_dir: Path
    logs_dir: Path
    git_dir: Path
    tasks_dir: Path
    dashboard_dir: Path
    runs_dir: Path
    backend: Path
    frontend: Path
    deploy: Path
    docs_repo: Path

    def ensure(self) -> None:
        for d in (
            self.reports_dir,
            self.runtime_dir,
            self.status_dir,
            self.logs_dir,
            self.git_dir,
            self.tasks_dir,
            self.dashboard_dir,
            self.runs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def resolve_plan_paths(plan_name: str, root: Path | None = None) -> PlanPaths:
    if not plan_name or not plan_name.strip():
        raise ValueError("plan_name must be provided")

    root = (root or _default_root()).resolve()
    plans = root / "HeysoDiaryDocs" / "docs" / "plans"
    plan_dir = plans / plan_name
    runtime = plan_dir / ".runtime"
    return PlanPaths(
        plan_name=plan_name,
        root=root,
        docs=root / "HeysoDiaryDocs",
        plans=plans,
        plan_dir=plan_dir,
        reports_dir=plan_dir / "reports",
        runtime_dir=runtime,
        status_dir=runtime / "status",
        logs_dir=runtime / "logs",
        git_dir=runtime / "git",
        tasks_dir=runtime / "tasks",
        dashboard_dir=runtime / "dashboard",
        runs_dir=runtime / "runs",
        backend=root / "HeysoDiaryBackEnd",
        frontend=root / "HeysoDiaryFrontEnd",
        deploy=root / "heysoDiaryDeploy",
        docs_repo=root / "HeysoDiaryDocs",
    )


def _default_root() -> Path:
    # src/heyso_ai_forge/paths.py -> ../../.. = HeysoAiForge -> parent = HeysoDiary repo root
    return Path(__file__).resolve().parents[3]
