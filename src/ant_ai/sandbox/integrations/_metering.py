"""Counts the model calls of a run, and ends it when its budget is spent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ant_ai.agent.agent_tool import AgentSource
from ant_ai.llm.protocol import ChatLLM
from ant_ai.tools.tool import ToolUnavailableError

if TYPE_CHECKING:
    from pydantic import BaseModel

    from ant_ai.agent.base import BaseAgent
    from ant_ai.core.message import BaseMessage
    from ant_ai.core.response import ChatLLMResponse
    from ant_ai.core.types import InvocationContext
    from ant_ai.tools.tool import Tool


class BudgetExceededError(ToolUnavailableError):
    """A run used up its model calls or tokens, which ends it, nested agents' too."""


@dataclass
class Usage:
    """The calls and tokens of one model, or of one agent."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_tokens: int = 0


class Meter:
    """Adds up the model calls of a run and ends it when its budget is spent.

    `usage` is by model, `by_agent` by the name of the agent that made the calls.
    """

    def __init__(
        self, *, max_tokens: int | None = None, max_llm_calls: int | None = None
    ) -> None:
        self.calls: int = 0
        self.usage: dict[str, Usage] = {}
        self.by_agent: dict[str, Usage] = {}
        self._max_tokens: int | None = max_tokens
        self._max_llm_calls: int | None = max_llm_calls

    def start_call(self) -> None:
        """Count a call.

        Raises:
            BudgetExceededError: The budget is spent.
        """
        used = sum(u.input_tokens + u.output_tokens for u in self.usage.values())
        if self._max_tokens is not None and used >= self._max_tokens:
            raise BudgetExceededError(
                f"The run used {used} tokens of {self._max_tokens}"
            )
        if self._max_llm_calls is not None and self.calls >= self._max_llm_calls:
            raise BudgetExceededError(f"The run made {self.calls} model calls")
        self.calls += 1

    def add(
        self, model: str, response: ChatLLMResponse, agent: str = ""
    ) -> ChatLLMResponse:
        usage: dict[str, Any] = response.usage or {}
        details: dict[str, Any] = usage.get("prompt_tokens_details") or {}
        for total in (
            self.usage.setdefault(model, Usage()),
            self.by_agent.setdefault(agent, Usage()),
        ):
            total.calls += 1
            total.input_tokens += usage.get("prompt_tokens") or 0
            total.output_tokens += usage.get("completion_tokens") or 0
            total.cache_tokens += details.get("cached_tokens") or 0
        return response


class MeteredLLM(ChatLLM):
    """Another `llm`, whose calls `meter` counts."""

    def __init__(self, llm: ChatLLM, meter: Meter, agent: str = "") -> None:
        self._llm: ChatLLM = llm
        self._meter: Meter = meter
        self._agent: str = agent
        self.model: str = llm.model
        self.api_key: str | None = None
        self.api_base: str | None = None

    def invoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        self._meter.start_call()
        response = self._llm.invoke(
            messages, ctx=ctx, tools=tools, response_format=response_format
        )
        return self._meter.add(self.model, response, self._agent)

    async def ainvoke(
        self,
        messages: list[BaseMessage],
        *,
        ctx: InvocationContext | None = None,
        tools: list | None = None,
        response_format: dict | type[BaseModel] | None = None,
    ) -> ChatLLMResponse:
        self._meter.start_call()
        response = await self._llm.ainvoke(
            messages, ctx=ctx, tools=tools, response_format=response_format
        )
        return self._meter.add(self.model, response, self._agent)


def metered(agent: BaseAgent, meter: Meter, llm: ChatLLM | None) -> BaseAgent:
    """A copy of `agent` and its nested agents, answered by `llm` if given.

    `meter` counts the calls of the copies; tools kept on the host may share
    their agents with other trials.
    """

    def metered_tool(tool: Tool) -> Tool:
        source = tool._source
        if not isinstance(source, AgentSource):
            return tool
        return source.rebuild(metered(source.agent, meter, llm))

    return agent._with_tools(
        metered_tool, llm=MeteredLLM(llm or agent.llm, meter, agent.name)
    )
