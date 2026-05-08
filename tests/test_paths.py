from heyso_ai_forge.paths import resolve_plan_paths


def test_resolve_plan_paths_layout(tmp_path):
    p = resolve_plan_paths("260417_user_management", root=tmp_path)
    assert p.plan_dir == tmp_path / "HeysoDiaryDocs" / "docs" / "plans" / "260417_user_management"
    assert p.reports_dir.name == "reports"
    assert p.runtime_dir.name == ".runtime"
    assert p.git_dir == p.runtime_dir / "git"
    assert p.dashboard_dir == p.runtime_dir / "dashboard"


def test_resolve_plan_paths_ensure_creates_dirs(tmp_path):
    p = resolve_plan_paths("x", root=tmp_path)
    p.plan_dir.mkdir(parents=True)
    p.ensure()
    assert p.reports_dir.exists()
    assert p.logs_dir.exists()
    assert p.git_dir.exists()


def test_empty_plan_name_raises():
    import pytest

    with pytest.raises(ValueError):
        resolve_plan_paths("")
