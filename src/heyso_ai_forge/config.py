"""Role and model configuration.

Encapsulates the role definitions ported from agent-common.ps1
``Get-DefaultRoleDefinitions`` with the new BE/FE reviewer split.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .paths import PlanPaths

RoleName = Literal[
    "leader",
    "be_dev",
    "fe_dev",
    "be_reviewer",
    "fe_reviewer",
    "leader_review",
    "qa",
    "leader_final",
]

ALL_ROLES: tuple[RoleName, ...] = (
    "leader",
    "be_dev",
    "fe_dev",
    "be_reviewer",
    "fe_reviewer",
    "leader_review",
    "qa",
    "leader_final",
)


@dataclass(frozen=True)
class ModelOverrides:
    leader: str | None = None
    be_dev: str | None = None
    fe_dev: str | None = None
    be_reviewer: str | None = None
    fe_reviewer: str | None = None
    leader_review: str | None = None
    qa: str | None = None
    leader_final: str | None = None


DEFAULT_MODELS: dict[RoleName, str] = {
    "leader": "claude-opus-4-7",
    "be_dev": "gpt-5.5",
    "fe_dev": "gpt-5.5",
    "be_reviewer": "claude-sonnet-4-6",
    "fe_reviewer": "claude-sonnet-4-6",
    "leader_review": "claude-opus-4-7",
    "qa": "claude-haiku-4-5",
    "leader_final": "claude-opus-4-7",
}


def resolve_provider(model: str) -> Literal["anthropic", "openai"]:
    m = model.lower()
    if m.startswith("gpt-") or m.startswith("o1") or m.startswith("o3") or "codex" in m:
        return "openai"
    if m.startswith("claude-") or "opus" in m or "sonnet" in m or "haiku" in m:
        return "anthropic"
    raise ValueError(f"Cannot resolve provider for model: {model}")


@dataclass(frozen=True)
class RoleConfig:
    role: RoleName
    model: str
    provider: Literal["anthropic", "openai"]
    working_directory: Path
    prompt_candidates: tuple[Path, ...]
    addendum_aliases: tuple[str, ...]
    report_path: Path
    out_log_path: Path
    err_log_path: Path
    needs_git_artifacts: bool
    diff_path: Path | None = None
    changed_files_path: Path | None = None

    @property
    def prompt_path(self) -> Path:
        for p in self.prompt_candidates:
            if p.exists():
                return p
        return self.prompt_candidates[0]


def _role_definitions(paths: PlanPaths) -> dict[RoleName, dict]:
    return {
        "leader": dict(
            working_directory=paths.root,
            prompt_candidates=("prompt_leader.md", "prompt_master.md"),
            addendum_aliases=("leader", "master"),
            report_filename="leader_report.md",
            needs_git_artifacts=False,
        ),
        "be_dev": dict(
            working_directory=paths.backend,
            prompt_candidates=("prompt_backend.md", "prompt_developer.md"),
            addendum_aliases=("backend", "be_dev", "developer", "dev"),
            report_filename="be_dev_report.md",
            needs_git_artifacts=True,
            diff_filename="be_dev_diff.patch",
            changed_files_filename="be_dev_changed_files.txt",
        ),
        "fe_dev": dict(
            working_directory=paths.frontend,
            prompt_candidates=("prompt_frontend.md", "prompt_developer.md"),
            addendum_aliases=("frontend", "fe_dev", "developer", "dev"),
            report_filename="fe_dev_report.md",
            needs_git_artifacts=True,
            diff_filename="fe_dev_diff.patch",
            changed_files_filename="fe_dev_changed_files.txt",
        ),
        "be_reviewer": dict(
            working_directory=paths.root,
            prompt_candidates=("prompt_be_reviewer.md", "prompt_reviewer.md"),
            addendum_aliases=("be_reviewer", "be_review", "backend_reviewer", "reviewer", "review"),
            report_filename="be_reviewer_report.md",
            needs_git_artifacts=False,
        ),
        "fe_reviewer": dict(
            working_directory=paths.root,
            prompt_candidates=("prompt_fe_reviewer.md", "prompt_reviewer.md"),
            addendum_aliases=("fe_reviewer", "fe_review", "frontend_reviewer", "reviewer", "review"),
            report_filename="fe_reviewer_report.md",
            needs_git_artifacts=False,
        ),
        "leader_review": dict(
            working_directory=paths.root,
            prompt_candidates=("prompt_leader.md", "prompt_master.md"),
            addendum_aliases=("leader", "leader_review", "master"),
            report_filename="leader_review_report.md",
            needs_git_artifacts=False,
        ),
        "qa": dict(
            working_directory=paths.root,
            prompt_candidates=("prompt_qa.md",),
            addendum_aliases=("qa",),
            report_filename="qa_report.md",
            needs_git_artifacts=False,
        ),
        "leader_final": dict(
            working_directory=paths.root,
            prompt_candidates=("prompt_leader.md", "prompt_master.md"),
            addendum_aliases=("leader", "leader_final", "master"),
            report_filename="leader_final_report.md",
            needs_git_artifacts=False,
        ),
    }


def build_role_configs(
    paths: PlanPaths,
    overrides: ModelOverrides | None = None,
) -> dict[RoleName, RoleConfig]:
    overrides = overrides or ModelOverrides()
    defs = _role_definitions(paths)
    out: dict[RoleName, RoleConfig] = {}

    for role_name, d in defs.items():
        model = getattr(overrides, role_name) or DEFAULT_MODELS[role_name]
        provider = resolve_provider(model)
        candidates = tuple(paths.plan_dir / name for name in d["prompt_candidates"])
        out[role_name] = RoleConfig(  # type: ignore[arg-type]
            role=role_name,  # type: ignore[arg-type]
            model=model,
            provider=provider,
            working_directory=d["working_directory"],
            prompt_candidates=candidates,
            addendum_aliases=tuple(d["addendum_aliases"]),
            report_path=paths.reports_dir / d["report_filename"],
            out_log_path=paths.logs_dir / f"{role_name}.out.log",
            err_log_path=paths.logs_dir / f"{role_name}.err.log",
            needs_git_artifacts=d["needs_git_artifacts"],
            diff_path=(paths.git_dir / d["diff_filename"]) if "diff_filename" in d else None,
            changed_files_path=(paths.git_dir / d["changed_files_filename"]) if "changed_files_filename" in d else None,
        )
    return out
