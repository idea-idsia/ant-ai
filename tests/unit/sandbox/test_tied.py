from __future__ import annotations

import pytest

from ant_ai.sandbox.integrations import _tied
from ant_ai.sandbox.protocol import SandboxError


@pytest.mark.parametrize(
    ("error", "asked"),
    [("No such container: c", 0), ("removal of container c is already in progress", 3)],
)
async def test_a_removal_that_docker_began_is_awaited(monkeypatch, error, asked):
    still_there = ["id\n", "id\n", ""]
    commands: list[str] = []

    async def run(executable: str, *args: str) -> str:
        commands.append(args[0])
        if args[0] == "rm":
            raise SandboxError(error)
        return still_there.pop(0)

    monkeypatch.setattr(_tied, "run", run)
    await _tied.remove_container("docker", "c")
    assert commands == ["rm", *["ps"] * asked]
