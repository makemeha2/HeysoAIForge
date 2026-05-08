"""Sandboxed tools for be_dev / fe_dev ReAct agents."""
from __future__ import annotations

import functools
import subprocess
from pathlib import Path

from langchain_core.tools import StructuredTool


def _display_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _emit_tool(event: str, **kw) -> None:
    try:
        from langgraph.config import get_stream_writer

        w = get_stream_writer()
    except Exception:
        return
    try:
        w({"event": event, **kw})
    except Exception:
        pass


def _wrap_with_events(role: str | None, name: str, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _emit_tool("tool_call_start", role=role, tool=name)
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            _emit_tool("tool_call_done", role=role, tool=name, error=str(exc))
            raise
        _emit_tool("tool_call_done", role=role, tool=name)
        return result

    return wrapper


def make_dev_tools(working_directory: Path, *, role: str | None = None) -> list[StructuredTool]:
    """Create file/shell tools scoped to ``working_directory``."""
    wd = working_directory.resolve()

    def resolve_safe(path: str) -> Path:
        raw = Path(path)
        target = raw.resolve() if raw.is_absolute() else (wd / raw).resolve()
        if target != wd and wd not in target.parents:
            raise ValueError(f"sandbox violation: {target} is outside {wd}")
        return target

    def read_file(path: str) -> str:
        """Read a UTF-8 text file under the working directory."""
        return resolve_safe(path).read_text(encoding="utf-8")

    def write_file(path: str, content: str) -> str:
        """Create or overwrite a UTF-8 text file under the working directory."""
        p = resolve_safe(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {_display_path(p, wd)} ({len(content)} chars)"

    def edit_file(path: str, old_string: str, new_string: str) -> str:
        """Replace exactly one occurrence of old_string in a UTF-8 text file."""
        p = resolve_safe(path)
        text = p.read_text(encoding="utf-8")
        count = text.count(old_string)
        if count != 1:
            raise ValueError(f"old_string matched {count} times; expected exactly 1")
        p.write_text(text.replace(old_string, new_string), encoding="utf-8")
        return f"edited {_display_path(p, wd)}"

    def list_directory(path: str = ".") -> str:
        """List direct children of a directory under the working directory."""
        p = resolve_safe(path)
        return "\n".join(
            sorted(c.name + ("/" if c.is_dir() else "") for c in p.iterdir())
        )

    def glob_files(pattern: str) -> str:
        """Return files matching a glob pattern under the working directory."""
        matches = []
        for p in wd.glob(pattern):
            rp = p.resolve()
            if rp == wd or wd in rp.parents:
                matches.append(rp.relative_to(wd).as_posix())
        return "\n".join(sorted(matches))

    def run_shell(command: str, timeout_sec: int = 120) -> str:
        """Run a shell command in the working directory and return bounded output."""
        timeout = max(1, min(int(timeout_sec), 120))
        try:
            r = subprocess.run(
                command,
                cwd=wd,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return f"timeout after {timeout}s\n--- stdout ---\n{exc.stdout or ''}\n--- stderr ---\n{exc.stderr or ''}"
        return (
            f"exit={r.returncode}\n"
            f"--- stdout ---\n{r.stdout[-4000:]}\n"
            f"--- stderr ---\n{r.stderr[-2000:]}"
        )

    raw = [read_file, write_file, edit_file, list_directory, glob_files, run_shell]
    return [
        StructuredTool.from_function(
            _wrap_with_events(role, fn.__name__, fn),
            name=fn.__name__,
            description=fn.__doc__ or "",
        )
        for fn in raw
    ]
