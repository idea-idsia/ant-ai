from __future__ import annotations

from pathlib import Path

from ant_ai.agent.agent import Agent
from ant_ai.core.message import Message
from ant_ai.core.types import State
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
