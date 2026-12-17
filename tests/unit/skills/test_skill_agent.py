from __future__ import annotations

from pathlib import Path

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.message import Message
from ant_ai.core.types import State
from ant_ai.tools.builtins.filesystem_tool import FilesystemTool
from ant_ai.tools.tool import ToolError
from tests.fakes import ScriptedLLM

PROMPT = "You are a helpful agent."


def _agent(skills: Path | None, llm: ScriptedLLM | None = None) -> Agent:
    return Agent(
        name="test", system_prompt=PROMPT, llm=llm or ScriptedLLM(), skills=skills
    )


def test_without_skills_the_system_message_is_the_prompt():
    assert _agent(None).system_message.content == PROMPT


async def test_skills_reach_the_llm_in_the_system_message(make_skill):
    make_skill(name="pdf-tool", description="Handles PDFs.")
    skills_path = make_skill(
        name="git-tool",
        description="Git operations.",
        allowed_tools=["Bash(git:*)", "Read"],
    )
    llm = ScriptedLLM("ok")
    agent = _agent(skills_path, llm)
    await agent.ainvoke(State(messages=[Message(role="user", content="go")]))

    system = llm.requests[0].messages[0]
    assert system.role == "system"
    assert system.content.startswith(PROMPT)
    assert "## Skills System" in system.content
    assert "- **pdf-tool**: Handles PDFs." in system.content
    assert "- **git-tool**: Git operations." in system.content
    assert "Allowed tools: Bash(git:*), Read" in system.content
    assert str(skills_path / "pdf-tool" / "SKILL.md") in system.content
    assert agent.system_prompt == PROMPT


async def test_the_file_tool_reads_skills_outside_its_workspace(make_skill, tmp_path):
    skills_path = make_skill(name="pdf-tool", instructions="Use pdftotext.")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    files = FilesystemTool(workspace_root=str(workspace))
    Agent(
        name="test",
        system_prompt=PROMPT,
        llm=ScriptedLLM(),
        tools=[files],
        skills=skills_path,
    )

    skill_md = skills_path / "pdf-tool" / "SKILL.md"
    assert "Use pdftotext." in await files.read_file(str(skill_md))
    with pytest.raises(ToolError, match="escapes"):
        await files.write_file(str(skill_md), "changed")
