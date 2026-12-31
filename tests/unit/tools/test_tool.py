from __future__ import annotations

import asyncio
import inspect
import threading
from enum import StrEnum
from typing import Any

import pytest
from pydantic import BaseModel

from ant_ai.core.message import ToolCall, ToolFunction
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import (
    TOOL_NAME,
    Tool,
    current_tool_call,
    to_tool_name,
    tool,
    truncate,
)


class Color(StrEnum):
    RED = "red"
    BLUE = "blue"


class Point(BaseModel):
    x: int


def _expanded(namespace: Tool) -> dict[str, Tool]:
    return {t.name: t for t in ToolRegistry(tools=[namespace]).tools}


def test_tool_decorator_builds_a_function_tool():
    @tool
    def ping(host: str, n: int = 1) -> str:
        """Ping something."""
        return f"ping:{host}:{n}"

    assert ping.name == "ping"
    assert ping.description == "Ping something."
    assert ping("example.com") == "ping:example.com:1"
    assert ping.invoke(host="x", n=2) == "ping:x:2"
    assert ping.model_dump() == {
        "type": "function",
        "function": {
            "name": "ping",
            "description": "Ping something.",
            "parameters": ping.parameters,
        },
    }


def test_parameters_follow_the_signature():
    @tool
    def f(
        x: int,
        y: str = "hi",
        *args: Any,
        color: Color = Color.RED,
        at: Point | None = None,
        ctx: Any = None,
        **kwargs: Any,
    ) -> None: ...

    props = f.parameters["properties"]
    assert set(props) == {"x", "y", "color", "at"}
    assert props["x"]["type"] == "integer"
    assert props["y"] == {"default": "hi", "title": "Y", "type": "string"}
    assert props["color"] == {
        "type": "string",
        "enum": ["red", "blue"],
        "title": "Color",
        "default": "red",
    }
    assert f.parameters["required"] == ["x"]


@pytest.mark.parametrize(
    ("func", "wants"),
    [
        pytest.param(lambda query, ctx=None: query, True, id="ctx"),
        pytest.param(lambda query: query, False, id="no-ctx"),
    ],
)
def test_wants_context_is_set_by_a_ctx_parameter(func, wants: bool):
    t = tool(name="t")(func)
    assert t.wants_context is wants
    assert list(t.parameters["properties"]) == ["query"]


def test_tool_decorator_with_options():
    class Args(BaseModel):
        x: int

    @tool(name="custom", description="Custom desc", args_model=Args)
    def fn(x: int) -> int:
        return x + 1

    assert (fn.name, fn.description) == ("custom", "Custom desc")
    assert fn.parameters == Args.model_json_schema()
    assert fn.invoke(x=1) == 2


async def test_async_tool():
    @tool
    async def af(x: int) -> int:
        await asyncio.sleep(0)
        return x + 1

    assert await af.ainvoke(x=4) == 5
    pending = af.invoke(x=1)
    assert inspect.isawaitable(pending)
    assert await pending == 2


async def test_ainvoke_runs_a_sync_tool_off_the_event_loop_thread():
    @tool
    def where() -> int:
        return threading.get_ident()

    assert await where.ainvoke() != threading.get_ident()


async def test_ainvoke_runs_a_sync_tool_with_the_callers_context():
    call = ToolCall(id="c1", function=ToolFunction(name="seen", arguments="{}"))

    @tool
    def seen() -> ToolCall | None:
        return current_tool_call.get()

    token = current_tool_call.set(call)
    try:
        assert await seen.ainvoke() is call
    finally:
        current_tool_call.reset(token)


class Math(Tool):
    """Math tools."""

    def add(self, x: int, y: int) -> int:
        """Add x and y."""
        return x + y

    def mul(self, x: int, y: int) -> int:
        return x * y

    def search(self, query: str, ctx: Any | None = None) -> str:
        """Search."""
        return query


def test_namespace_tool_expands_to_one_tool_per_method():
    ns = Math()
    assert (ns.name, ns.description, ns.is_namespace) == ("Math", "Math tools.", True)
    tools = _expanded(ns)
    assert set(tools) == {"Math_add", "Math_mul", "Math_search"}
    assert tools["Math_add"].description == "Add x and y."
    assert tools["Math_mul"].description == "Method mul on Math"
    assert tools["Math_add"].invoke(x=2, y=3) == 5
    assert tools["Math_mul"].invoke(x=3, y=4) == 12
    assert tools["Math_search"].wants_context is True
    assert list(tools["Math_search"].parameters["properties"]) == ["query"]


def test_namespace_methods_inherited_from_intermediate_tool_subclass():
    class Protocol:
        def fetch(self) -> int:
            raise NotImplementedError

    class Base(Protocol, Tool):
        def exposed(self, x: int) -> int:
            """Exposed tool method."""
            return self.fetch() + x

    class Concrete(Base):
        def fetch(self) -> int:
            return 10

    tools = _expanded(Concrete())
    assert list(tools) == ["Concrete_exposed"]
    assert tools["Concrete_exposed"].invoke(x=5) == 15


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda ns: ns.invoke(), id="invoke"),
        pytest.param(lambda ns: asyncio.run(ns.ainvoke()), id="ainvoke"),
        pytest.param(lambda ns: ns(), id="call"),
    ],
)
def test_namespace_tool_cannot_be_invoked_directly(call):
    with pytest.raises(RuntimeError, match="namespace Tool directly"):
        call(Math())


@pytest.mark.parametrize(
    ("text", "name"),
    [("get-weather_1", "get-weather_1"), ("Test Writer (beta)", "Test_Writer__beta_")],
)
def test_to_tool_name_replaces_what_providers_reject(text: str, name: str) -> None:
    assert to_tool_name(text) == name


def test_to_tool_name_keeps_two_long_names_apart() -> None:
    names = {to_tool_name("x" * 100 + end) for end in "ab"}
    assert len(names) == 2
    assert all(TOOL_NAME.fullmatch(n) for n in names)


@pytest.mark.parametrize(
    ("keep", "hint", "expected"),
    [
        ("both", None, "abc\n[… 4 characters left out …]\nhij"),
        ("start", None, "abcdef\n[… 4 characters left out …]"),
        ("end", "ask for less", "[… 4 characters left out: ask for less …]\nefghij"),
    ],
)
def test_truncate_keeps_the_part_asked_with_a_note(keep, hint, expected) -> None:
    assert truncate("abcdefghij", 6, keep=keep, hint=hint) == expected


def test_truncate_leaves_a_text_that_fits() -> None:
    assert truncate("abcdef", 6) == "abcdef"


def test_a_long_result_keeps_its_start_and_end_by_default() -> None:
    @tool(max_output_chars=10)
    def big() -> dict:
        return {"data": "x" * 100}

    shown = big.process_output(big.invoke(), "big", {})

    assert shown.startswith('{"dat')
    assert shown.endswith('x"}')
    assert "[… 102 characters left out: call the tool again with narrower" in shown


def test_a_result_that_fits_or_has_no_limit_is_kept_as_it_is() -> None:
    @tool(max_output_chars=None)
    def unlimited() -> dict:
        return {"data": "x" * 100_000}

    assert unlimited.process_output({"a": 1}, "unlimited", {}) == {"a": 1}
    assert unlimited.process_output(unlimited.invoke(), "unlimited", {}) == {
        "data": "x" * 100_000
    }


def test_the_class_of_a_method_tool_processes_its_output() -> None:
    seen: list[tuple[str, dict]] = []

    class Notes(Tool):
        def read(self, title: str) -> str:
            """Read a note."""
            return "body of " + title

        def process_output(self, output, name, args):
            seen.append((name, args))
            return output.upper()

    [read] = Notes()._expand_namespace()

    assert read._output_for_model(read.invoke(title="a"), {"title": "a"}) == "BODY OF A"
    assert seen == [("read", {"title": "a"})]
