"""How files are packed for a sandbox."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tarfile
    from collections.abc import Callable


def owned_by(
    owner: tuple[int, int], *, read_only: bool = False
) -> Callable[[tarfile.TarInfo], tarfile.TarInfo]:
    """A `tarfile` filter giving each file to `owner`; `read_only` also for them."""

    def prepare(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid, info.gid = owner
        info.uname = info.gname = ""
        if read_only:
            executable: bool = info.isdir() or bool(info.mode & 0o100)
            info.mode = 0o755 if executable else 0o644
        return info

    return prepare
