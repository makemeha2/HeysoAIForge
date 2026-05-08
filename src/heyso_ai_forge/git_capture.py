"""be_dev / fe_dev diff 및 changed-files 캡처.

기존 PowerShell ``Invoke-GitArtifactCapture`` 와 동일한 출력 위치/이름.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from .config import RoleConfig


def capture_git_artifacts(role_config: RoleConfig) -> tuple[Path | None, Path | None]:
    if not role_config.needs_git_artifacts:
        return None, None
    wd = role_config.working_directory
    if not (wd / ".git").exists() and not _is_inside_git(wd):
        return None, None

    diff_path = role_config.diff_path
    changed_path = role_config.changed_files_path

    if diff_path is not None:
        diff_path.parent.mkdir(parents=True, exist_ok=True)
        diff_text = _run(["git", "-C", str(wd), "diff", "--", "."])
        diff_path.write_text(diff_text, encoding="utf-8")

    if changed_path is not None:
        changed_path.parent.mkdir(parents=True, exist_ok=True)
        changed_text = _run(["git", "-C", str(wd), "status", "--short"])
        changed_path.write_text(changed_text, encoding="utf-8")

    return diff_path, changed_path


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        return out.stdout or ""
    except FileNotFoundError:
        return ""


def _is_inside_git(path: Path) -> bool:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
        )
        return out.returncode == 0 and out.stdout.strip() == "true"
    except FileNotFoundError:
        return False
