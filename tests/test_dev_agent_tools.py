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


def test_edit_file_requires_exactly_one_match(tmp_path: Path):
    tools = _tool_map(tmp_path)
    tools["write_file"].invoke({"path": "dup.txt", "content": "x\nx\n"})

    with pytest.raises(ValueError, match="expected exactly 1"):
        tools["edit_file"].invoke(
            {"path": "dup.txt", "old_string": "x", "new_string": "y"}
        )
