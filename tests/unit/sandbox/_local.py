"""A sandbox backend that isolates nothing: commands are local subprocesses."""

from __future__ import annotations

import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from ant_ai.environment import Command, ExecResult, LocalEnvironment
from ant_ai.sandbox.layout import PROJECT_DIR, PYTHON, SITE_DIR
from ant_ai.sandbox.protocol import Network

REPO = Path(__file__).parents[3]


class LocalBackend(LocalEnvironment):
    """Runs the real worker with this interpreter, on the code of this repository.

    The paths of the runtime are replaced in every command. The files of the tools
    are copied to a temporary directory.
    """

    def __init__(self, workdir: Path) -> None:
        super().__init__(workdir)
        self._copied = tempfile.TemporaryDirectory()
        self.project = Path(self._copied.name, "project").resolve()
        self.commands: list[str] = []
        self._paths: dict[str, str] = {
            PYTHON: sys.executable,
            SITE_DIR: str(REPO / "src"),
            PROJECT_DIR: str(self.project),
        }

    async def start(self, *, network: Network) -> None:
        pass

    async def exec(self, command: Command, **options: Any) -> ExecResult:
        text = command if isinstance(command, str) else shlex.join(command)
        self.commands.append(text)
        # Nothing here can belong to root.
        command = text.replace("chown -R 0:0", ": ") if "chown" in text else command
        # Every command runs as the user of the tests.
        options.pop("user", None)
        local = (
            self._local(command)
            if isinstance(command, str)
            else [self._local(part) for part in command]
        )
        return await super().exec(local, **options)

    async def read_file(self, path: str) -> bytes:
        return await super().read_file(self._local(path))

    async def upload(self, source: Path, target: str) -> None:
        _copy(source, Path(self._local(target)))

    async def download(self, source: str, target: Path) -> None:
        _copy(Path(self._local(source)), target)

    async def close(self) -> None:
        pass

    def _local(self, text: str) -> str:
        for path, local in self._paths.items():
            text = text.replace(path, local)
        return text


def _copy(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source, target)
