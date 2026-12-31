from __future__ import annotations

import pytest

from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import Tool, tool


@tool
def echo(msg: str) -> str:
    """Echo the message."""
    return msg


@tool
def ping(host: str) -> str:
    """Ping a host."""
    return f"pong:{host}"


class Calc(Tool):
    """Simple calculator namespace."""

    def add(self, x: int, y: int) -> int:
        """Add x and y."""
        return x + y

    def mul(self, x: int, y: int) -> int:
        """Multiply x by y."""
        return x * y


def test_registered_tools_are_listed_looked_up_and_serialized():
    registry = ToolRegistry(tools=[echo])
    registry.register(ping)

    assert "echo" in registry and "nonexistent" not in registry
    assert registry["ping"] is ping
    assert [t.name for t in registry.tools] == ["echo", "ping"]
    assert registry.to_serialized() == [echo.model_dump(), ping.model_dump()]


def test_remove_unregisters_the_tool():
    registry = ToolRegistry(tools=[echo])
    registry.remove("echo")
    assert "echo" not in registry
    with pytest.raises(KeyError, match="not registered"):
        registry.remove("echo")
    with pytest.raises(KeyError, match="not found in registry"):
        registry["echo"]


def test_register_duplicate_raises():
    registry = ToolRegistry(tools=[echo])
    with pytest.raises(ValueError, match="already registered"):
        registry.register(echo)


@pytest.mark.parametrize("name", ["remote.echo", "my echo", "écho", "x" * 65])
def test_a_name_providers_reject_is_refused(name: str):
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="is not valid"):
        registry.register(tool(name=name)(lambda: None))
    assert registry.tools == []


async def test_namespace_tool_registers_its_methods_not_itself():
    registry = ToolRegistry(tools=[Calc()])

    assert [t.name for t in registry.tools] == ["Calc_add", "Calc_mul"]
    assert registry["Calc_add"].invoke(x=2, y=3) == 5
    assert await registry["Calc_mul"].ainvoke(x=3, y=4) == 12
    with pytest.raises(ValueError, match="already registered"):
        registry.register(Calc())


def test_namespace_collision_leaves_registry_unchanged():
    @tool(name="Calc_mul")
    def taken(x: int) -> int:
        """Already uses the name."""
        return x

    registry = ToolRegistry(tools=[taken])

    with pytest.raises(ValueError, match="'Calc_mul' is already registered"):
        registry.register(Calc())

    assert registry.tools == [taken]
