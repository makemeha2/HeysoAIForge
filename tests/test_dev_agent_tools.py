from __future__ import annotations

from pathlib import Path

import pytest

from heyso_ai_forge.agents.tools import make_dev_tools


def _tool_map(tmp_path: Path):
    return {tool.name: tool for tool in make_dev_tools(tmp_path)}


def test_file_tools_write_read_edit_and_glob(tmp_path: Path):
    tools = _tool_map(tmp_path)

    assert "wrote src/example.txt" in tools["write_file"].invoke(
        {"path": "src/example.txt", "content": "hello\n"}
    )
    assert tools["read_file"].invoke({"path": "src/example.txt"}) == "hello\n"
    assert "edited src/example.txt" in tools["edit_file"].invoke(
        {
            "path": "src/example.txt",
            "old_string": "hello",
            "new_string": "hello forge",
        }
    )
    assert tools["read_file"].invoke({"path": "src/example.txt"}) == "hello forge\n"
    assert "src/example.txt" in tools["glob_files"].invoke({"pattern": "src/*.txt"})
    assert "src/" in tools["list_directory"].invoke({"path": "."})


def test_tools_reject_paths_outside_working_directory(tmp_path: Path):
    tools = _tool_map(tmp_path)
    outside = tmp_path.parent / "outside.txt"

    with pytest.raises(ValueError, match="sandbox violation"):
        tools["write_file"].invoke({"path": str(outside), "content": "nope"})


def test_tool_emits_start_and_done_events(tmp_path: Path, monkeypatch):
    """tool 호출 시 progress 이벤트가 emit 되어 monitor 의 tools 컬럼이 갱신된다."""
    from heyso_ai_forge.agents import tools as tools_mod

    captured: list[dict] = []

    class FakeWriter:
        def __call__(self, payload):
            captured.append(payload)

    def fake_get_stream_writer():
        return FakeWriter()

    # langgraph.config.get_stream_writer 를 우리 구현으로 패치
    import langgraph.config as lg_cfg
    monkeypatch.setattr(lg_cfg, "get_stream_writer", fake_get_stream_writer)

    devs = make_dev_tools(tmp_path, role="be_dev")
    tmap = {t.name: t for t in devs}
    tmap["write_file"].invoke({"path": "a.txt", "content": "x"})

    events = [e for e in captured if e.get("event", "").startswith("tool_call_")]
    assert any(e["event"] == "tool_call_start" and e["role"] == "be_dev" for e in events)
    assert any(e["event"] == "tool_call_done" and e["role"] == "be_dev" for e in events)

    # ProgressMonitor 가 tool_calls 누적하는지 확인
    from heyso_ai_forge.progress import ProgressMonitor
    mon = ProgressMonitor()
    for e in events:
        mon.handle(e)
    assert mon.role_progress["be_dev"].tool_calls == 1


def test_edit_file_requires_exactly_one_match(tmp_path: Path):
    tools = _tool_map(tmp_path)
    tools["write_file"].invoke({"path": "dup.txt", "content": "x\nx\n"})

    with pytest.raises(ValueError, match="expected exactly 1"):
        tools["edit_file"].invoke(
            {"path": "dup.txt", "old_string": "x", "new_string": "y"}
        )
