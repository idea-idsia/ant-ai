"""Agents whose tools the tests run in the sandbox, with their loop on the host."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ant_ai import Agent, InvocationContext, Message, Tool, tool
from ant_ai.agent.subagent import SubagentTool
from ant_ai.llm.integrations.openai_llm import OpenAIChat
from ant_ai.tools.builtins import HumanInputNeededTool, ShellTool
from ant_ai.tools.tool import current_tool_call
from tests.fakes import ScriptedLLM


class Point(BaseModel):
    x: int


class Counter(Tool):
    count: int = 0

    def add(self) -> int:
        """Add one."""
        self.count += 1
        return self.count


class OwnWay(Tool):
    """Has its own `ainvoke`."""

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        return os.getpid()


@tool
def pid() -> int:
    """The process the tool runs in."""
    print("noise on stdout")
    return os.getpid()


@tool
def helper_pid() -> int:
    """The process the helper's tool runs in."""
    return os.getpid()


@tool
def results(kind: str) -> Any:
    """Return a result of some type."""
    return {
        "model": Point(x=1),
        "dict": {"a": [1, None, "é "]},
        "bool": True,
        "none": None,
        "float": 1.5,
        "path": Path("/a"),
        "tuple": (1, 2),
    }[kind]


@tool
def session(ctx: InvocationContext | None = None) -> str:
    """The session and call of the model."""
    call = current_tool_call.get()
    return f"{ctx and ctx.session_id} {call and call.id}"


@tool
def fail() -> str:
    """Fail."""
    raise ValueError("no luck")


@tool
def die() -> str:
    """Kill the process."""
    os.write(2, b"last words")
    os._exit(7)


@tool
def hang() -> str:
    """Start a child that outlives its caller, then block."""
    child = subprocess.Popen(["sleep", "600"])
    Path("child.pid").write_text(str(child.pid))
    time.sleep(600)
    return ""


@tool
def where() -> str:
    """Where the tool runs."""
    return f"{Path.cwd()} {os.environ['ANT_AI_WORKSPACE']}"


@tool
def echo(text: str) -> str:
    """Return the text."""
    return text


@tool
def huge() -> str:
    """Return more than one message can hold."""
    return "x" * (33 * 1024 * 1024)


@tool
async def wait(name: str) -> str:
    """Wait to be cancelled."""
    Path(f"{name}.started").touch()
    try:
        await asyncio.sleep(60)
    finally:
        Path(f"{name}.stopped").touch()
    return ""


class Panic(BaseException):
    pass


@tool
async def escape(kind: str) -> str:
    """Raise what is not an `Exception`, or an error that is not valid text."""
    if kind == "surrogate":
        raise ValueError("\ud800")
    raise asyncio.CancelledError if kind == "cancelled" else Panic("out")


@tool
def break_outbox() -> str:
    """Make every later write to the outbox fail, as a full disk does."""
    for fd in os.listdir("/dev/fd"):
        with suppress(OSError):
            if os.fstat(int(fd)).st_ino == _outbox().stat().st_ino:
                os.dup2(os.open(os.devnull, os.O_RDONLY), int(fd))
    return "never arrives"


def _outbox() -> Path:
    return Path(sys.argv[2]) / "outbox.jsonl"


@tool
def nap() -> str:
    """Sleep a little."""
    time.sleep(0.5)
    return "rested"


class OwnLLM(ScriptedLLM):
    """A model of the user's that overrides every way to call it."""

    def invoke(self, *_: Any, **__: Any) -> Any:
        return "answered"

    async def ainvoke(self, *_: Any, **__: Any) -> Any:
        return "answered"

    def stream(self, *_: Any, **__: Any) -> Any:
        return "answered"


own_llm = OwnLLM()


@tool
async def ask_model(kind: str) -> str:
    """Call a model."""
    prompt = [Message(role="user", content="hi")]
    if kind == "new":
        await OpenAIChat("m").ainvoke(prompt)
    elif kind == "late":

        class Late(OwnLLM):
            async def ainvoke(self, *_: Any, **__: Any) -> Any:
                return "answered"

        await Late().ainvoke(prompt)
    elif kind == "invoke":
        own_llm.invoke(prompt)
    elif kind == "ainvoke":
        await own_llm.ainvoke(prompt)
    else:
        own_llm.stream(prompt)
    return "answered"


@tool
def model_name() -> str:
    """Use a model without calling it."""
    return own_llm.model


helper = Agent(
    name="helper",
    description="Helps.",
    system_prompt="Help.",
    llm=ScriptedLLM(),
    tools=[helper_pid],
)

agent = Agent(
    name="lead",
    system_prompt="Work.",
    llm=ScriptedLLM(),
    tools=[
        pid, results, session, fail, die, hang, where, echo, huge, wait, nap, escape,
        break_outbox, ask_model, model_name, helper,
        Counter(), OwnWay(name="own_way"), HumanInputNeededTool(), ShellTool(),
        SubagentTool(),
    ],
    planning=True,
)  # fmt: skip
