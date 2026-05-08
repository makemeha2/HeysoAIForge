from pathlib import Path

import pytest

from heyso_ai_forge.config import build_role_configs
from heyso_ai_forge.paths import resolve_plan_paths
from heyso_ai_forge.prompts import build_prompt, find_addendum_files


@pytest.fixture
def fake_plan(tmp_path: Path):
    plan_name = "sample"
    plans = tmp_path / "HeysoDiaryDocs" / "docs" / "plans" / plan_name
    plans.mkdir(parents=True)
    (plans / "prompt_leader.md").write_text("# LEADER BASE PROMPT\n", encoding="utf-8")
    (plans / "prompt_backend.md").write_text("# BE BASE\n", encoding="utf-8")
    (plans / "prompt_reviewer.md").write_text("# REVIEWER FALLBACK\n", encoding="utf-8")
    (plans / "prompt_addendum_001_common.md").write_text("COMMON ADDENDUM\n", encoding="utf-8")
    (plans / "prompt_leader_addendum_002_only_for_leader.md").write_text("LEADER ONLY\n", encoding="utf-8")
    (plans / "prompt_backend_addendum_010_be.md").write_text("BACKEND ADDENDUM\n", encoding="utf-8")
    (plans / "plan.md").write_text(
        "# Plan\nOwner: top priority directive\nPLAN_BODY_MARKER\n", encoding="utf-8"
    )

    paths = resolve_plan_paths(plan_name, root=tmp_path)
    paths.ensure()
    return paths


def test_addendum_discovery_for_leader(fake_plan):
    roles = build_role_configs(fake_plan)
    files = find_addendum_files(fake_plan.plan_dir, roles["leader"].addendum_aliases)
    names = [p.name for p in files]
    assert "prompt_addendum_001_common.md" in names
    assert "prompt_leader_addendum_002_only_for_leader.md" in names
    assert "prompt_backend_addendum_010_be.md" not in names


def test_addendum_discovery_for_be_dev(fake_plan):
    roles = build_role_configs(fake_plan)
    files = find_addendum_files(fake_plan.plan_dir, roles["be_dev"].addendum_aliases)
    names = [p.name for p in files]
    assert "prompt_addendum_001_common.md" in names
    assert "prompt_backend_addendum_010_be.md" in names
    assert "prompt_leader_addendum_002_only_for_leader.md" not in names


def test_be_reviewer_falls_back_to_prompt_reviewer(fake_plan):
    roles = build_role_configs(fake_plan)
    be_rev = roles["be_reviewer"]
    # No prompt_be_reviewer.md exists, fall back to prompt_reviewer.md
    assert be_rev.prompt_path.name == "prompt_reviewer.md"


def test_build_prompt_contains_owner_and_slim_rules_for_leader(fake_plan):
    roles = build_role_configs(fake_plan)
    prompt = build_prompt(roles["leader"], fake_plan.plan_dir, owner_directives="DB 스키마 변경 금지")
    assert "OWNER DIRECTIVE" in prompt
    assert "DB 스키마 변경 금지" in prompt
    assert "작업지시 작성 규칙" in prompt
    assert "LEADER BASE PROMPT" in prompt
    assert "COMMON ADDENDUM" in prompt
    assert "LEADER ONLY" in prompt
    # plan.md priority footer
    assert "plan.md" in prompt
    # plan.md 본문이 포함되어야 한다
    assert "PLAN_BODY_MARKER" in prompt
    # OWNER DIRECTIVE 가 LEADER BASE PROMPT 보다 먼저 등장해야 한다
    assert prompt.index("OWNER DIRECTIVE") < prompt.index("LEADER BASE PROMPT")


def test_build_prompt_for_be_dev_does_not_have_leader_rules(fake_plan):
    roles = build_role_configs(fake_plan)
    prompt = build_prompt(roles["be_dev"], fake_plan.plan_dir, owner_directives="")
    assert "작업지시 작성 규칙" not in prompt
    assert "BE BASE" in prompt
    assert "BACKEND ADDENDUM" in prompt
