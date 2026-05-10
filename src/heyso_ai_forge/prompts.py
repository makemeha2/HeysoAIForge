"""Prompt assembly.

Mirrors agent-common.ps1 ``Get-AgentPromptText`` / ``Get-PlanAddendumFiles``
with two additions:

* an Owner directive header is prepended (highest priority)
* for leader-family roles, a fixed slim-instruction-document policy block is
  prepended right after the Owner directive
"""
from __future__ import annotations

from pathlib import Path

from .config import RoleConfig

LEADER_ROLES = {"leader", "leader_review", "leader_final"}

LEADER_SLIM_RULES = """\
## 작업지시 작성 규칙 (필수 준수)
- 작업자(be_dev/fe_dev)에게 넘기는 지시 문서는 "그 작업을 수행하기 위해 반드시 필요한 정보만" 담는다.
- 다음은 포함하지 않는다: 배경 서사, 의사결정 히스토리, 다른 역할의 책임, 향후 로드맵, 일반론적 베스트 프랙티스.
- 다음은 반드시 포함한다: 변경 대상 파일/모듈, 입력·출력 계약, 수용 기준(Acceptance Criteria), 영향 받는 기존 동작, 금지 사항.
- 분량 가이드: BE/FE 각 작업지시는 본문 기준 60줄 이내를 목표로 한다. 초과 시 부록(Appendix)으로 분리하고 본문은 링크로만 참조.
- 코드 예시는 "필요한 시그니처 1~2개"만 제시. 전체 구현 예시 작성 금지.
- 모호하거나 결정 불가한 항목은 추측해 채우지 말고 `OPEN_QUESTION:` 으로 명시한다.
"""

REPORT_CONTROL_RULES = """\
## 보고서 제어 블록 규칙 (필수 준수)
- 모든 최종 보고서의 첫 줄은 반드시 `CONTROL:` 이어야 한다.
- `CONTROL:` 바로 아래에 필요한 기계 판독 필드를 먼저 작성하고, 빈 줄 하나 뒤에 본문을 작성한다.
- 예시:
CONTROL:
ROLE: <현재 역할명>
BE_REQUIRED: true|false
FE_REQUIRED: true|false
REWORK_REQUIRED: true|false
REWORK_TARGETS: none|be_dev|fe_dev|be_dev, fe_dev
QA_ALLOWED: true|false
DECISION: COMPLETED|REWORK_REQUIRED|BLOCKED
- 해당 역할과 무관한 필드는 현재 판단 가능한 값으로 채운다. 모르겠으면 진행 허용 값으로 추측하지 말고 `false` 또는 `BLOCKED`를 사용한다.
- `leader_review`는 QA가 진행해도 된다고 판단한 경우에만 `QA_ALLOWED: true`를 쓴다. 재작업이 필요하면 `QA_ALLOWED: false`와 `REWORK_REQUIRED: true`를 함께 쓴다.
"""


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8-sig", errors="replace")


def find_addendum_files(plan_dir: Path, aliases: tuple[str, ...]) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for p in sorted(plan_dir.glob("prompt_addendum_*.md")):
        if p not in seen:
            files.append(p)
            seen.add(p)
    for alias in aliases:
        for p in sorted(plan_dir.glob(f"prompt_{alias}_addendum_*.md")):
            if p not in seen:
                files.append(p)
                seen.add(p)
    return files


def build_prompt(
    role_config: RoleConfig,
    plan_dir: Path,
    owner_directives: str = "",
) -> str:
    sections: list[str] = []

    if owner_directives.strip():
        sections.append(
            "> ⚠️ OWNER DIRECTIVE — 다른 모든 지시보다 우선합니다.\n"
            + "\n".join(f"> {line}" if line else ">" for line in owner_directives.strip().splitlines())
        )

    if role_config.role in LEADER_ROLES:
        sections.append(LEADER_SLIM_RULES.rstrip())

    sections.append(REPORT_CONTROL_RULES.rstrip())

    base_path = role_config.prompt_path
    if base_path.exists():
        sections.append(_read(base_path))
    else:
        sections.append(
            f"(역할 프롬프트 파일을 찾을 수 없습니다: {base_path.name}. "
            "plan 디렉터리에 해당 파일을 추가하세요.)"
        )

    addenda = find_addendum_files(plan_dir, role_config.addendum_aliases)
    if addenda:
        sections.append(
            "\n---\n## 추가 요구사항 문서\n아래 문서를 기존 프롬프트와 함께 반드시 반영하라."
        )
        for f in addenda:
            sections.append(f"\n### {f.name}\n{_read(f)}")

    plan_md_path = plan_dir / "plan.md"
    if plan_md_path.exists():
        plan_text = _read(plan_md_path)
        sections.append(
            "\n---\n## 실행 우선순위\n- plan.md 에 확정 의사결정이 있으면 그 내용을 최우선 기준으로 따른다."
        )
        sections.append(f"\n### plan.md\n{plan_text}")

    return "\n".join(sections)
