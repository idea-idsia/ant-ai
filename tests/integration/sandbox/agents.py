"""An ordinary agent, which knows nothing about sandboxes.

The tests copy this file to a project of its own, so it imports only ant_ai.
"""

from __future__ import annotations

import os
from pathlib import Path

from ant_ai import Agent, tool
from ant_ai.environment import LocalEnvironment
from ant_ai.llm.integrations.openai_llm import OpenAIChat
from ant_ai.tools.builtins import FilesystemTool, ShellTool


@tool
def count_lines(path: str) -> int:
    """Count the lines in a file."""
    with open(path) as file:
        return len(file.readlines())


@tool
def search_db(query: str) -> str:
    """Search the internal database."""
    return f"{query}: {os.environ['DB_PASSWORD']}"


agent = Agent(
    name="coder",
    system_prompt="Solve the task with your tools.",
    llm=OpenAIChat("gpt-4o-mini"),
    tools=[ShellTool(interactive=True), FilesystemTool(), count_lines, search_db],
)

# Its shell runs in the worker: with an `env` of its own, it is not bound.
worker = Agent(
    name="worker",
    system_prompt="Solve the task with your tools.",
    llm=OpenAIChat("gpt-4o-mini"),
    tools=[ShellTool(env=LocalEnvironment(), interactive=True)],
)


class OwnFiles(FilesystemTool):
    """Not bound to the sandbox, as it may do more than act through its `env`."""


def make_agent(seen: list[str], skills: Path) -> Agent:
    """An agent with tools that no module holds."""

    @tool
    def look(path: str) -> list[str]:
        """Look at a file and the environment."""
        seen.append(Path(path).read_text())
        return [*seen, os.environ["TOKEN"], os.environ.get("DB_PASSWORD", "none")]

    @tool
    def die() -> None:
        """End the process."""
        os._exit(3)

    return Agent(
        name="a",
        system_prompt="p",
        llm=OpenAIChat("gpt-4o-mini"),
        tools=[look, die, OwnFiles(name="F")],
        skills=skills,
    )
