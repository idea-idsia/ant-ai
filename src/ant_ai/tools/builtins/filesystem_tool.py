from __future__ import annotations

import asyncio
import os
import posixpath
import re
import threading
from collections.abc import AsyncGenerator, Generator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from re import Pattern
from weakref import WeakValueDictionary

import pathspec
from pydantic import Field, PrivateAttr

from ant_ai.environment.local import LocalEnvironment
from ant_ai.environment.protocol import Environment
from ant_ai.tools.tool import Tool, ToolError

# Lists the entries under `$1` down to `$2` levels, each as `d <path>` or `f <path>`.
_LIST = (
    'find -H "$1" -mindepth 1 -maxdepth "$2" '
    "\\( -type d -exec printf 'd %s\\n' {} + \\) -o -exec printf 'f %s\\n' {} +"
)
# Prints `<file>:<line>:<text>` for each line under `$1`, down to `$2` levels, that
# matches `$3`: a Perl regex, or an extended one where grep has no other, unless
# `$4` says that it would mean something else there (status 3). The pattern is tried
# first (status 2), as `find` does not pass on how grep failed.
_GREP = """mode=-P
if ! echo x | grep -qP x 2>/dev/null; then
  [ -z "$4" ] || exit 3
  mode=-E
fi
grep $mode -e "$3" </dev/null
[ $? -le 1 ] || exit 2
find -H "$1" -maxdepth "$2" -type f -exec grep -snIH $mode -e "$3" -- {} +
"""
# What an extended regex lacks or reads differently: `\d`, `\t`, `(?...)`, lazy and
# possessive quantifiers, and escapes in brackets.
_NOT_EXTENDED: Pattern[str] = re.compile(
    r"\\[dDAZtrnfvxuU]|\(\?|[*+?}][?+]|\[\^?\]?[^\]]*\\"
)

# One for each file being changed, whichever tool changes it and in whichever loop.
_locks: WeakValueDictionary[tuple[int | None, str], threading.Lock] = (
    WeakValueDictionary()
)
_locks_guard = threading.Lock()


@asynccontextmanager
async def _locked(env: Environment, target: str) -> AsyncGenerator[None]:
    """Take turns on a file, so that an edit never writes back one that another
    call changed after it was read."""
    key = (None if isinstance(env, LocalEnvironment) else id(env), target)
    with _locks_guard:
        lock = _locks.setdefault(key, threading.Lock())
    while not lock.acquire(blocking=False):
        await asyncio.sleep(0.01)
    try:
        yield
    finally:
        lock.release()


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

        fs = FilesystemTool(workspace_root="/workspace")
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
        The files are those of `env`: this machine by default, or the sandbox that
        the agent is placed in. All paths are resolved relative to
        `workspace_root` and kept within it; a path that repeats the root, such as
        `/workspace/src/a.py` for the root `/workspace`, means `src/a.py`.
        Failures -- a missing file, an invalid regex, an attempt to escape the
        workspace (e.g. "../etc/passwd", "/absolute/path") -- raise `ToolError`,
        which `ToolStep` turns into a recoverable `ERROR: ...` message for the
        agent and marks as an error. On another environment than this machine,
        links that lead out of the workspace are followed, and `search` uses its
        `grep`: with Perl regular expressions, or extended ones
        where it has no others, as on Alpine.
    """

    env: Environment = Field(
        default_factory=LocalEnvironment,
        exclude=True,
        description="Whose files: this machine by default, or a sandbox.",
    )
    workspace_root: str = Field(
        default=".",
        description="The directory the tools work in, from the environment's "
        "working directory.",
    )
    read_only_dirs: list[Path] = Field(
        default_factory=list,
        description="Directories outside the workspace that `read_file` may read "
        "too, such as the folders of skills.",
    )
    max_output: int = Field(
        default=50_000,
        description="The most characters `read_file`, `list_dir` and `search` "
        "return; the rest is left out with a note saying so.",
    )
    _ignore_spec: pathspec.PathSpec | None = PrivateAttr(default=None)
    _ignore_loaded: bool = PrivateAttr(default=False)

    def __init__(self, workspace_root: str | Path | None = None, **data):
        if workspace_root is not None:
            data["workspace_root"] = str(workspace_root)
        super().__init__(**data)

    def _runs_on_host(self) -> bool:
        # Bound to a sandbox, it acts on it from here.
        return not isinstance(self.env, LocalEnvironment)

    def _bind_to(self, env: Environment, *, terminal: bool) -> Tool | None:
        # Not a subclass, which may do more than act through its `env`.
        if type(self) is not FilesystemTool or "env" in self.model_fields_set:
            return None
        return FilesystemTool.model_validate({**dict(self), "env": env})

    @property
    def _local(self) -> bool:
        return isinstance(self.env, LocalEnvironment)

    @property
    def _root(self) -> str:
        """The workspace's absolute path in the environment."""
        if self._local:
            return str(Path(self.env.workdir, self.workspace_root).resolve())
        return posixpath.normpath(posixpath.join(self.env.workdir, self.workspace_root))

    async def read_file(
        self, path: str, offset: int = 1, limit: int | None = None
    ) -> str:
        """Read a file. Path is relative to the workspace root. Without `offset` and `limit` the whole file is returned; for a long file, pass `offset` (first line, counting from 1 as `search` does) and `limit` (number of lines) to read only that part."""
        if offset < 1:
            raise ToolError("offset must be 1 or more")
        if limit is not None and limit < 1:
            raise ToolError("limit must be 1 or more")
        text: str = await self._read(path, readable=True)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if offset == 1 and limit is None:
            return self._cap(text, "pass `offset` and `limit` to read the rest")
        lines: list[str] = text.splitlines(keepends=True)
        if offset > max(len(lines), 1):
            raise ToolError(
                f"offset {offset} is past the end of {path} ({len(lines)} lines)"
            )
        start: int = offset - 1
        end: int | None = None if limit is None else start + limit
        return self._cap("".join(lines[start:end]), "pass a smaller `limit`")

    async def edit_file(
        self, path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> str:
        """Replace `old_string` with `new_string` in a file, leaving the rest unchanged. Path is relative to the workspace root. `old_string` must appear exactly once, so include enough surrounding text to make it unique; set `replace_all` to replace every occurrence."""
        if not old_string:
            raise ToolError("old_string is empty")
        if old_string == new_string:
            raise ToolError("old_string and new_string are the same")
        with _tool_errors(path):
            target: str = self._checked(path)
        async with _locked(self.env, target):
            # Bytes as they are: line endings and invalid UTF-8 stay.
            text: str = await self._read(path, errors="surrogateescape")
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
            edited = pattern.sub(replace, text, count=0 if replace_all else 1)
            with _tool_errors(path):
                await self.env.write_file(
                    target, edited.encode("utf-8", errors="surrogateescape")
                )
        replaced: int = count if replace_all else 1
        return f"Replaced {replaced} occurrence{'' if replaced == 1 else 's'} in {path}"

    async def write_file(self, path: str, content: str) -> str:
        """Write content to a file, overwriting if it exists. Creates parent directories as needed. Path is relative to the workspace root."""
        data = content.encode("utf-8")
        with _tool_errors(path):
            target: str = self._checked(path)
            async with _locked(self.env, target):
                await self.env.write_file(target, data)
        return f"Written {len(data)} bytes to {path}"

    async def list_dir(self, path: str = ".", depth: int = 4) -> list[str]:
        """List files and directories recursively at the given path, up to `depth` levels deep. Path is relative to the workspace root. Defaults to workspace root."""
        await self._load_ignore_spec()
        with _tool_errors(path, missing="directory"):
            target: str = self._checked(path)
            if self._local:
                results: list[str] = []
                await asyncio.to_thread(
                    self._walk, Path(target), Path(target), depth, results
                )
            else:
                results = await self._list_remote(target, depth)
        return self._cap_list(sorted(results))

    async def _list_remote(self, target: str, depth: int) -> list[str]:
        listed = await self.env.exec(["sh", "-c", _LIST, "sh", target, str(depth + 1)])
        if not listed.ok:
            if "No such file" in listed.err:
                raise FileNotFoundError(listed.err.strip())
            raise OSError(listed.err.strip() or "cannot list the directory")
        results: list[str] = []
        for line in listed.out.splitlines():
            kind, _, entry = line.partition(" ")
            is_dir = kind == "d"
            if self._is_ignored_path(entry, is_dir):
                continue
            rel = posixpath.relpath(entry, target)
            results.append(f"{rel}/" if is_dir else rel)
        return results

    def _walk(self, base: Path, current: Path, depth: int, results: list[str]) -> None:
        """Collect paths (relative to `base`) of entries under `current`, recursing up to `depth` levels."""
        for entry in current.iterdir():
            if not self._is_inside(entry):
                continue
            is_dir = entry.is_dir()
            if self._is_ignored_path(str(entry), is_dir):
                continue
            rel = str(entry.relative_to(base))
            results.append(f"{rel}/" if is_dir else rel)
            if is_dir and depth > 0:
                self._walk(base, entry, depth - 1, results)

    async def search(self, pattern: str, path: str = ".", depth: int = 4) -> str:
        """Search for a regex pattern recursively within path, up to `depth` levels deep. Path is relative to the workspace root. Returns matching lines in the format 'file:lineno: content'."""
        await self._load_ignore_spec()
        try:
            root: str = self._checked(path)
            regex: Pattern[str] = re.compile(pattern)
        except ValueError as e:
            raise ToolError(str(e)) from e
        except re.error as e:
            raise ToolError(f"invalid regex pattern: {e}") from e
        if self._local:
            results = await asyncio.to_thread(
                self._search_local, Path(root), regex, depth
            )
        else:
            results = await self._search_remote(root, pattern, depth)
        if not results:
            return "No matches found"
        return self._cap("\n".join(results), "narrow the `path` or the pattern")

    def _search_local(self, root: Path, regex: Pattern[str], depth: int) -> list[str]:
        results: list[str] = []
        for file in self._searchable_files(root, depth):
            self._search_file(file, regex, results)
        return results

    async def _search_remote(self, root: str, pattern: str, depth: int) -> list[str]:
        perl_only = "1" if _NOT_EXTENDED.search(pattern) else ""
        found = await self.env.exec(
            ["sh", "-c", _GREP, "sh", root, str(depth + 1), pattern, perl_only],
            max_output=4 * self.max_output,
        )
        if found.returncode == 3:
            raise ToolError(
                "grep takes only extended regular expressions here: write [0-9] for "
                "\\d, and use no (?...), lazy quantifiers or escapes in brackets"
            )
        failed = found.err.strip() and not found.stdout
        if failed or found.returncode not in (0, 1):
            raise ToolError(f"search failed: {found.err.strip()}")
        results: list[str] = []
        for line in found.out.splitlines():
            file, _, rest = line.partition(":")
            lineno, _, text = rest.partition(":")
            if not lineno.isdecimal() or self._is_ignored_path(file, False):
                continue
            results.append(f"{posixpath.relpath(file, self._root)}:{lineno}: {text}")
        return sorted(results, key=lambda r: (r.count("/"), r))

    def _searchable_files(self, root: Path, depth: int) -> Iterator[Path]:
        """Yield the files `search` reads under `root`, up to `depth` levels deep."""
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            dirnames[:] = [
                d
                for d in dirnames
                if not self._is_ignored_path(str(Path(dirpath, d)), True)
            ]
            if len(Path(dirpath).relative_to(root).parts) >= depth:
                dirnames.clear()
            for filename in sorted(filenames):
                file: Path = Path(dirpath) / filename
                if (
                    file.is_file()
                    and self._is_inside(file)
                    and not self._is_ignored_path(str(file), False)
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
                    rel: Path = file.relative_to(self._root)
                    results.append(f"{rel}:{lineno}: {line}")
        except Exception:
            return

    async def _load_ignore_spec(self) -> None:
        """Read the workspace's `.gitignore`, once."""
        if self._ignore_loaded:
            return
        try:
            data = await self.env.read_file(posixpath.join(self._root, ".gitignore"))
        except OSError:
            data = None
        if data is not None:
            lines = data.decode("utf-8", errors="replace").splitlines()
            self._ignore_spec = pathspec.PathSpec.from_lines("gitwildmatch", lines)
        self._ignore_loaded = True

    def _is_ignored_path(self, entry: str, is_dir: bool) -> bool:
        if self._ignore_spec is None:
            return False
        rel: str = Path(entry).relative_to(self._root).as_posix()
        return self._ignore_spec.match_file(f"{rel}/" if is_dir else rel)

    async def _read(
        self, path: str, readable: bool = False, errors: str = "replace"
    ) -> str:
        """Read a workspace file as text, turning failures into `ToolError`.

        With `readable`, also a file of `read_only_dirs`. `errors` is that of
        `bytes.decode`.
        """
        with _tool_errors(path, missing="file"):
            target = self._readable(path) if readable else None
            data: bytes = await self.env.read_file(target or self._checked(path))
        return data.decode("utf-8", errors=errors)

    def _readable(self, path: str) -> str | None:
        """`path` if it is in one of `read_only_dirs`."""
        if not self.read_only_dirs:
            return None
        if self._local:
            target = Path(self._root, path).resolve()
            dirs = (directory.resolve() for directory in self.read_only_dirs)
            return str(target) if any(map(target.is_relative_to, dirs)) else None
        target_text = posixpath.normpath(posixpath.join(self._root, path))
        for directory in self.read_only_dirs:
            base = posixpath.normpath(str(directory))
            if target_text == base or target_text.startswith(base + "/"):
                return target_text
        return None

    def _checked(self, path: str) -> str:
        """The absolute path of `path`, ensuring it stays within the workspace.

        Raises:
            ValueError: It leads out of the workspace.
        """
        root: str = self._root
        if self._local:
            resolved = Path(root, path).resolve()
            inside = resolved.is_relative_to(root)
        else:
            resolved = posixpath.normpath(posixpath.join(root, path))
            inside = resolved == root or resolved.startswith(root.rstrip("/") + "/")
        if not inside:
            raise ValueError(f"Path '{path}' escapes the workspace boundary")
        return str(resolved)

    def _is_inside(self, entry: Path) -> bool:
        """Whether `entry`, with symlinks followed, stays within the workspace."""
        return entry.resolve().is_relative_to(self._root)

    def _cap(self, text: str, hint: str) -> str:
        if len(text) <= self.max_output:
            return text
        left = len(text) - self.max_output
        return f"{text[: self.max_output]}\n[… {left:,} more characters: {hint} …]"

    def _cap_list(self, entries: list[str]) -> list[str]:
        kept, size = [], 0
        for entry in entries:
            size += len(entry) + 1
            if size > self.max_output:
                kept.append(
                    f"[… {len(entries) - len(kept):,} more entries: pass a smaller `depth` or a subdirectory …]"
                )
                break
            kept.append(entry)
        return kept
