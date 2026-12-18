from __future__ import annotations

import os
import re
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from re import Pattern
from typing import TYPE_CHECKING, Any

import pathspec
from pydantic import Field, PrivateAttr

from ant_ai.tools.tool import Tool, ToolError, truncate

if TYPE_CHECKING:
    from ant_ai.tools.owner import ToolOwner

# The tool calls of one step run in parallel: edits and writes take turns, so an
# edit never writes back a file that another call changed after it was read.
_WRITE_LOCK: threading.Lock = threading.Lock()
_HINTS: dict[str, str] = {
    "read_file": "pass `offset` and `limit` to read the rest",
    "search": "narrow the `path` or the pattern",
}


@contextmanager
def _tool_errors(path: str, missing: str | None = None) -> Generator[None]:
    """Turn a workspace escape or an OS failure on `path` into `ToolError`.

    `missing` names what was not found when the failure is `FileNotFoundError`.
    """
    try:
        yield
    except ValueError as e:
        raise ToolError(str(e)) from e
    except OSError as e:
        if missing is not None and isinstance(e, FileNotFoundError):
            raise ToolError(f"{missing} not found: {path}") from e
        raise ToolError(f"{e.strerror or e}: {path}") from e


def _edit_pattern(old_string: str) -> Pattern[str]:
    """Match `old_string` with each line break as either `\\n` or `\\r\\n`."""
    old_lines: list[str] = old_string.replace("\r\n", "\n").split("\n")
    return re.compile(r"\r?\n".join(map(re.escape, old_lines)))


def _check_occurrences(count: int, path: str, replace_all: bool) -> None:
    if count == 0:
        raise ToolError(f"old_string not found in {path}")
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_string appears {count} times in {path}: add surrounding text to make it unique, or set replace_all"
        )


class FilesystemTool(Tool):
    """
    Tools for reading and writing files within the agent workspace.

    Example:
        ```python
        from ant_ai.agent import Agent
        from ant_ai.tools.builtins.filesystem_tool import FilesystemTool

        fs = FilesystemTool(workspace_root="/path/to/project")
        agent = Agent(tools=[fs], ...)
        ```

        The agent can now call:

            - FilesystemTool_read_file(path="notes.txt")
            - FilesystemTool_read_file(path="big.log", offset=201, limit=50)
            - FilesystemTool_write_file(path="output.txt", content="hello")
            - FilesystemTool_edit_file(path="app.py", old_string="a - b", new_string="a + b")
            - FilesystemTool_list_dir(path="src/")
            - FilesystemTool_search(pattern="TODO", path="src/")

    Notes:
        All paths are resolved relative to `workspace_root` (the current directory
        by default) and kept within it; `read_file` may also read `read_only_dirs`.
        Failures -- a missing file, an invalid regex, an attempt to escape the
        workspace (e.g. "../etc/passwd", "/absolute/path") -- raise `ToolError`,
        which `ToolStep` turns into a recoverable `ERROR: ...` message for the
        agent and marks as an error.
    """

    workspace_root: Path = Path()
    read_only_dirs: list[Path] = Field(
        default_factory=list,
        description="Directories outside the workspace that `read_file` may read "
        "too, such as the folders of skills.",
    )
    _ignore_spec: pathspec.PathSpec | None = PrivateAttr(default=None)

    def __init__(self, workspace_root: str | Path = ".", **data):
        super().__init__(**data)
        self.workspace_root = Path(workspace_root).resolve()
        self._ignore_spec = self._load_ignore_spec()

    def bind_to(self, owner: ToolOwner) -> Tool:
        """Let this tool also read the directories `owner` may read, such as its skills'."""
        self.read_only_dirs = list(
            dict.fromkeys([*self.read_only_dirs, *owner.readable_dirs])
        )
        return self

    def _load_ignore_spec(self) -> pathspec.PathSpec | None:
        gitignore: Path = self.workspace_root / ".gitignore"
        if not gitignore.is_file():
            return None
        lines: list[str] = gitignore.read_text(encoding="utf-8").splitlines()
        return pathspec.PathSpec.from_lines("gitwildmatch", lines)

    def _is_ignored(self, entry: Path, is_dir: bool) -> bool:
        if self._ignore_spec is None:
            return False
        rel: str = entry.relative_to(self.workspace_root).as_posix()
        return self._ignore_spec.match_file(f"{rel}/" if is_dir else rel)

    def read_file(self, path: str, offset: int = 1, limit: int | None = None) -> str:
        """Read a file. Path is relative to the workspace root. Without `offset` and `limit` the whole file is returned; for a long file, pass `offset` (first line, counting from 1 as `search` does) and `limit` (number of lines) to read only that part."""
        if offset < 1:
            raise ToolError("offset must be 1 or more")
        if limit is not None and limit < 1:
            raise ToolError("limit must be 1 or more")
        text: str = self._read(path, readable=True)
        if offset == 1 and limit is None:
            return text
        lines: list[str] = text.splitlines(keepends=True)
        if offset > max(len(lines), 1):
            raise ToolError(
                f"offset {offset} is past the end of {path} ({len(lines)} lines)"
            )
        start: int = offset - 1
        end: int | None = None if limit is None else start + limit
        return "".join(lines[start:end])

    def edit_file(
        self, path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> str:
        """Replace `old_string` with `new_string` in a file, leaving the rest unchanged. Path is relative to the workspace root. `old_string` must appear exactly once, so include enough surrounding text to make it unique; set `replace_all` to replace every occurrence."""
        if not old_string:
            raise ToolError("old_string is empty")
        if old_string == new_string:
            raise ToolError("old_string and new_string are the same")
        with _WRITE_LOCK:
            # newline="": keep the file's own line endings on the way in and out;
            # surrogateescape: keep bytes that are not UTF-8 as they are.
            text: str = self._read(path, newline="", errors="surrogateescape")
            # The model writes "\n" even for a file with "\r\n": match either.
            file_eol: str = "\r\n" if "\r\n" in text else "\n"
            pattern: Pattern[str] = _edit_pattern(old_string)
            new_lines: list[str] = new_string.replace("\r\n", "\n").split("\n")

            def replace(match: re.Match[str]) -> str:
                found: str = match.group()
                eol: str = (
                    "\r\n" if "\r\n" in found else "\n" if "\n" in found else file_eol
                )
                return eol.join(new_lines)

            count: int = len(pattern.findall(text))
            _check_occurrences(count, path, replace_all)
            with _tool_errors(path):
                self._resolve(path).write_text(
                    pattern.sub(replace, text, count=0 if replace_all else 1),
                    encoding="utf-8",
                    errors="surrogateescape",
                    newline="",
                )
        replaced: int = count if replace_all else 1
        return f"Replaced {replaced} occurrence{'' if replaced == 1 else 's'} in {path}"

    def write_file(self, path: str, content: str) -> str:
        """Write content to a file, overwriting if it exists. Creates parent directories as needed. Path is relative to the workspace root."""
        with _tool_errors(path):
            target: Path = self._resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with _WRITE_LOCK:
                target.write_text(content, encoding="utf-8")
        return f"Written {len(content.encode('utf-8'))} bytes to {path}"

    def list_dir(self, path: str = ".", depth: int = 4) -> list[str]:
        """List files and directories recursively at the given path, up to `depth` levels deep. Path is relative to the workspace root. Defaults to workspace root."""
        results: list[str] = []
        with _tool_errors(path, missing="directory"):
            target: Path = self._resolve(path)
            self._walk(target, target, depth, results)
        return sorted(results)

    def _walk(self, base: Path, current: Path, depth: int, results: list[str]) -> None:
        """Collect paths (relative to `base`) of entries under `current`, recursing up to `depth` levels."""
        for entry in current.iterdir():
            if not self._is_inside(entry):
                continue
            is_dir = entry.is_dir()
            if self._is_ignored(entry, is_dir):
                continue
            rel = str(entry.relative_to(base))
            results.append(f"{rel}/" if is_dir else rel)
            if is_dir and depth > 0:
                self._walk(base, entry, depth - 1, results)

    def search(self, pattern: str, path: str = ".", depth: int = 4) -> str:
        """Search for a regex pattern recursively within path, up to `depth` levels deep. Path is relative to the workspace root. Returns matching lines in the format 'file:lineno: content'."""
        try:
            root: Path = self._resolve(path)
            regex: Pattern[str] = re.compile(pattern)
            results: list[str] = []
            for file in self._searchable_files(root, depth):
                self._search_file(file, regex, results)
            if not results:
                return "No matches found"
            return "\n".join(results)
        except ValueError as e:
            raise ToolError(str(e)) from e
        except re.error as e:
            raise ToolError(f"invalid regex pattern: {e}") from e

    def _searchable_files(self, root: Path, depth: int) -> Iterator[Path]:
        """Yield the files `search` reads under `root`, up to `depth` levels deep."""
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            dirnames[:] = [
                d for d in dirnames if not self._is_ignored(Path(dirpath, d), True)
            ]
            if len(Path(dirpath).relative_to(root).parts) >= depth:
                dirnames.clear()
            for filename in sorted(filenames):
                file: Path = Path(dirpath) / filename
                if (
                    file.is_file()
                    and self._is_inside(file)
                    and not self._is_ignored(file, False)
                ):
                    yield file

    def _search_file(self, file: Path, regex: Pattern[str], results: list[str]) -> None:
        """Append the lines of `file` matching `regex`; skip a file that fails to read."""
        try:
            for lineno, line in enumerate(
                file.read_text(encoding="utf-8", errors="replace").splitlines(),
                start=1,
            ):
                if regex.search(line):
                    rel: Path = file.relative_to(self.workspace_root)
                    results.append(f"{rel}:{lineno}: {line}")
        except Exception:
            return

    def _read(
        self,
        path: str,
        newline: str | None = None,
        errors: str = "replace",
        readable: bool = False,
    ) -> str:
        """Read a workspace file as text, turning failures into `ToolError`.

        With `readable`, also a file of `read_only_dirs`.
        """
        with _tool_errors(path, missing="file"):
            target: Path | None = self._readable(path) if readable else None
            return (target or self._resolve(path)).read_text(
                encoding="utf-8", errors=errors, newline=newline
            )

    def _readable(self, path: str) -> Path | None:
        """`path`, resolved, if it is in one of `read_only_dirs`."""
        target: Path = (self.workspace_root / path).resolve()
        dirs = (directory.resolve() for directory in self.read_only_dirs)
        return target if any(map(target.is_relative_to, dirs)) else None

    def _resolve(self, path: str) -> Path:
        """Resolve path relative to base, ensuring it stays within base."""
        resolved: Path = (self.workspace_root / path).resolve()
        if not resolved.is_relative_to(self.workspace_root):
            raise ValueError(f"Path '{path}' escapes the workspace boundary")
        return resolved

    def _is_inside(self, entry: Path) -> bool:
        """Whether `entry`, with symlinks followed, stays within the workspace."""
        return entry.resolve().is_relative_to(self.workspace_root)

    def process_output(self, output: Any, name: str, args: dict[str, Any]) -> Any:
        """Keep the start of a long file, listing or search, with how to get the rest."""
        if self.max_output_chars is None:
            return output
        if isinstance(output, list):
            return self._cap_list(output, self.max_output_chars)
        if not isinstance(output, str):
            return super().process_output(output, name, args)
        hint: str = _HINTS.get(name, "")
        if name == "read_file" and "limit" in args:
            hint = "pass a smaller `limit`"
        return truncate(output, self.max_output_chars, keep="start", hint=hint or None)

    @staticmethod
    def _cap_list(entries: list[str], max_chars: int) -> list[str]:
        kept: list[str] = []
        size: int = 0
        for entry in entries:
            size += len(entry) + 1
            if size > max_chars:
                left: int = len(entries) - len(kept)
                kept.append(
                    f"[… {left:,} more entries: pass a smaller `depth` or a subdirectory …]"
                )
                break
            kept.append(entry)
        return kept
