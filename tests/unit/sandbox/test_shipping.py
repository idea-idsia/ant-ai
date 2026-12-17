"""What leaves this process with a tool, and what keeps it here."""

from __future__ import annotations

import enum
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from functools import partial, wraps
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, PrivateAttr, SecretStr

from ant_ai import Tool, tool
from ant_ai.environment import LocalEnvironment
from ant_ai.sandbox.shipping import NotShippableError, ship, unship
from ant_ai.tools.builtins import ShellTool
from tests.fakes import ScriptedLLM
from tests.unit.sandbox._local import REPO

LIMIT = 3


class Color(enum.Enum):
    RED = 1


@dataclass
class Point:
    x: int


class Options(BaseModel):
    root: Path


class Handle:
    """Only holds a name, but of something that is here."""

    def __init__(self) -> None:
        self.container = "c1"


def sent(*tools: Tool) -> list[Tool]:
    """The tools as the worker has them, here in the same process."""
    keyed = {str(i): tool for i, tool in enumerate(tools)}
    shipment = ship(keyed)
    return list(unship(shipment.data, shipment.main).values())


def returning(value: Any) -> Tool:
    @tool
    def get() -> Any:
        """Return what was around it."""
        return value

    return get


def test_a_nested_function_keeps_what_it_uses():
    def shorten(text: str) -> str:
        return text[:LIMIT]

    def make(root: str):
        @tool
        def build(target: str = "all", *, dry: bool = True) -> str:
            """Build."""
            return f"{shorten(target)} {root} {dry}"

        return build

    original = make("/w")
    [copy] = sent(original)
    assert copy.invoke() == "all /w True"
    assert copy.invoke("target", dry=False) == "tar /w False"
    assert copy.model_dump() == original.model_dump()
    values = ship({"1": original}).values
    assert values == {"build": ["root"]}


def test_tools_sent_together_share_their_state():
    notes: list[str] = []

    @tool
    def save(note: str) -> None:
        """Save."""
        notes.append(note)

    @tool
    def read() -> list[str]:
        """Read."""
        return notes

    save_there, read_there = sent(save, read)
    save_there.invoke("a")
    assert read_there.invoke() == ["a"]
    assert notes == []


def test_functions_may_refer_to_themselves_and_each_other():
    def even(n: int) -> bool:
        return n == 0 or odd(n - 1)

    def odd(n: int) -> bool:
        return n != 0 and even(n - 1)

    @tool
    def is_even(n: int) -> bool:
        """Tell."""
        return even(n)

    assert sent(is_even)[0].invoke(6) is True


def test_wrapped_and_partial_functions():
    def loud(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            return function(*args, **kwargs).upper()

        return wrapper

    @tool
    @loud
    def say(text: str) -> str:
        """Say."""
        return text

    assert sent(say)[0].invoke("a") == "A"
    assert sent(returning(partial(int, "11", base=2)))[0].invoke()() == 3


@pytest.mark.parametrize(
    "value",
    [
        None, (1, 2), {1}, {"a": [b"x"]}, Color.RED, Point(1), Path("/a"),
        Options(root=Path("/r")), re.compile("a"), Point, os, len,
    ],
    ids=repr,
)  # fmt: skip
def test_data_and_importable_things_are_sent(value):
    assert sent(returning(value))[0].invoke() == value


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (threading.Lock(), "`value`, a live lock"),
        ({"db": [threading.Lock()]}, r"`value\['db'\]\[0\]`, a live lock"),
        (Handle(), "`value`, a live Handle"),
        (SecretStr("k"), "`value`, a secret"),
        (ScriptedLLM(), r"`value`, a model \(ScriptedLLM\)"),
        (sys.stdout, "`value`, a live"),
    ],
)
def test_something_live_is_refused_by_name(value, reason):
    with pytest.raises(NotShippableError, match=f"get uses .*{reason}"):
        ship({"1": returning(value)})


def test_a_class_inside_a_function_is_refused():
    class Local:
        pass

    with pytest.raises(NotShippableError, match="Local.* inside a function"):
        ship({"1": returning(Local)})


def test_every_tool_that_stays_is_named():
    fine, first = returning(1), returning(threading.Lock())
    second = returning(Handle())
    second.name = "other"
    with pytest.raises(NotShippableError) as error:
        ship({"1": fine, "2": first, "3": second})
    assert "get uses" in str(error.value)
    assert "other uses" in str(error.value)


class Counter(Tool):
    step: int = 1
    _count: int = PrivateAttr(default=0)

    def add(self) -> int:
        """Add."""
        self._count += self.step
        return self._count


class Locked(Tool):
    size: int = 1
    _lock: Any = PrivateAttr(default_factory=threading.Lock)

    def get(self) -> tuple[int, bool]:
        """Get."""
        with self._lock:
            return self.size, True


class Connected(Tool):
    _handle: Any = PrivateAttr(default=None)

    def get(self) -> bool:
        """Get."""
        return self._handle is not None


class Named(Tool):
    """Made from something that is not a field."""

    root: str = ""

    def __init__(self, root_of: str) -> None:
        super().__init__(root=f"/{root_of}")

    def get(self) -> str:
        """Get."""
        return self.root


def test_a_tool_class_keeps_its_fields_and_state():
    counter = Counter(step=2)
    counter.add()
    [copy] = sent(counter)
    assert isinstance(copy, Counter)
    assert (copy.add(), counter.add()) == (4, 4)
    named = sent(Named("a"))[0]
    assert isinstance(named, Named)
    assert named.get() == "/a"


def test_a_tool_class_makes_its_own_lock_again():
    [copy] = sent(Locked(size=5))
    assert isinstance(copy, Locked)
    assert copy.get() == (5, True)


def test_something_live_put_in_a_tool_is_refused():
    connected = Connected()
    connected._handle = threading.Lock()
    with pytest.raises(NotShippableError, match="Connected uses .*`_handle`"):
        ship({"1": connected})


def test_the_local_environment_is_the_machine_it_is_on(tmp_path, monkeypatch):
    shell = ShellTool(env=LocalEnvironment())
    shipment = ship({"1": shell})
    monkeypatch.setenv("ANT_AI_WORKSPACE", str(tmp_path))
    copy = unship(shipment.data, None)["1"]
    assert isinstance(copy, ShellTool)
    assert copy.env.workdir == str(tmp_path)


NOTEBOOK = """
import os
from ant_ai import tool
from ant_ai.sandbox.shipping import ship, unship

total = [0]

def helper(n):
    return n * 2

@tool
def add(n: int) -> int:
    "Add."
    total[0] += helper(n)
    return total[0]

@tool
def read() -> int:
    "Read."
    return total[0]

shipment = ship({"1": add, "2": read})
tools = unship(shipment.data, shipment.main)
tools["1"].invoke(2)
print(tools["2"].invoke(), total, "__main__" in shipment.modules)

class Mine: ...

@tool
def mine():
    "Use it."
    return Mine()
try:
    ship({"1": mine})
except ValueError as exc:
    print("notebook" in str(exc))
"""


def test_functions_of_a_notebook_go_with_what_they_use():
    ran = subprocess.run(
        [sys.executable, "-c", NOTEBOOK], cwd=REPO, capture_output=True, text=True
    )
    assert ran.stdout == "4 [0] False\nTrue\n", ran.stderr
