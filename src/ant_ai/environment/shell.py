"""File operations for any environment that runs POSIX shell commands."""

from __future__ import annotations

import errno
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence

from ant_ai.environment.protocol import Command, ExecResult

# What file operations may return; their output is never cut.
_UNLIMITED = 1 << 62

_PACK = r"""cd -- "$1" || exit 1
shift
exclude=$(mktemp) || exit 1
printf '%s\n' "$@" >"$exclude"
if [ -n "$ANT_AI_EXCLUDE_CACHES" ]; then
  find . -type f -name CACHEDIR.TAG | sed 's|/CACHEDIR.TAG$||' >>"$exclude"
fi
tar -cf - -X "$exclude" .
status=$?
rm -f "$exclude"
exit $status"""

_UNPACK = r"""mkdir -p -- "$1" && cd -- "$1" &&
find . -mindepth 1 -maxdepth 1 -exec rm -rf {} + && tar -xf -"""


class ShellEnvironment(ABC):
    """An `Environment` whose file operations are POSIX commands run by `exec`.

    Subclasses write `workdir` and `exec`, and may override the rest with
    something faster.
    """

    @property
    @abstractmethod
    def workdir(self) -> str: ...

    @abstractmethod
    async def exec(
        self,
        command: Command,
        *,
        stdin: bytes | None = None,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        user: str | None = None,
        timeout: float | None = None,
        max_output: int | None = None,
        on_output: Callable[[str], None] | None = None,
    ) -> ExecResult: ...

    async def read_file(self, path: str) -> bytes:
        result = await self.exec(["cat", "--", path], max_output=_UNLIMITED)
        _check(result, path)
        return result.stdout

    async def write_file(self, path: str, data: bytes) -> None:
        script = 'mkdir -p -- "$(dirname -- "$1")" && cat >"$1"'
        result = await self.exec(
            ["sh", "-c", script, "sh", path], stdin=data, max_output=_UNLIMITED
        )
        _check(result, path)

    async def pack(
        self,
        path: str = ".",
        *,
        exclude: Sequence[str] = (),
        exclude_caches: bool = True,
    ) -> bytes:
        result = await self.exec(
            ["sh", "-c", _PACK, "sh", path, *exclude],
            env={"ANT_AI_EXCLUDE_CACHES": "1"} if exclude_caches else None,
            max_output=_UNLIMITED,
        )
        _check(result, path)
        return result.stdout

    async def unpack(self, path: str, data: bytes) -> None:
        result = await self.exec(
            ["sh", "-c", _UNPACK, "sh", path], stdin=data, max_output=_UNLIMITED
        )
        _check(result, path)

    async def alive(self) -> bool:
        try:
            return (await self.exec("true", timeout=30)).ok
        except Exception:
            return False


def _check(result: ExecResult, path: str) -> None:
    """Raise the `OSError` that the failure of a file command stands for."""
    if result.ok:
        return
    message = result.err.strip() or f"exit status {result.returncode}"
    if "No such file" in message or "not found" in message:
        raise FileNotFoundError(errno.ENOENT, message, path)
    if "Is a directory" in message:
        raise IsADirectoryError(errno.EISDIR, message, path)
    if "Permission denied" in message:
        raise PermissionError(errno.EACCES, message, path)
    raise OSError(message)
