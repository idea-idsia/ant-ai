from __future__ import annotations

from abc import abstractmethod
from contextlib import aclosing
from hashlib import sha256
from typing import TYPE_CHECKING, Annotated, Any, cast, overload

from pydantic import (
    ConfigDict,
    Field,
    PrivateAttr,
    SkipValidation,
    field_validator,
    model_validator,
)

from ant_ai.agent.agent_tool import agent_as_tool
from ant_ai.agent.extensions import AgentExtensions
from ant_ai.agent.run import RunResult, run_state
from ant_ai.agent.skill_support import AgentSkills
from ant_ai.agent.turn import run_blocking, run_end, stream_turn
from ant_ai.core.exceptions import NoAnswerError
from ant_ai.llm.protocol import ChatLLM
from ant_ai.steps.usage import count_usage
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import Tool

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from pathlib import Path

    from pydantic import BaseModel

    from ant_ai.agent.loop.loop import BaseAgentLoop
    from ant_ai.core.events import BaseEvent
    from ant_ai.core.message import BaseMessage, Message
    from ant_ai.core.types import InvocationContext, State
    from ant_ai.hooks import CallTool


class BaseAgent(AgentSkills, AgentExtensions):
    """
    Base class for all agent implementations.

    Owns the public invocation and streaming APIs, hook chain, and
    identity fields. Subclasses implement `_make_loop()` to provide the
    reasoning loop.
    """

    name: str = Field(
        default="BaseAgent",
        description="Display name used in routing and observability.",
    )
    system_prompt: str = Field(description="System instruction for the LLM.")
    llm: Annotated[ChatLLM, SkipValidation]
    description: str = Field(
        default="A base agent.",
        description="Human-readable description of the agent for documentation.",
    )
    tools: list[Tool | BaseAgent] = Field(
        default_factory=list,
        description="Tools available to the agent. An agent in the list becomes "
        "its `as_tool()` with the default settings.",
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        description="Maximum number of times to retry after a hook returns RETRY.",
    )

    _registry: ToolRegistry = PrivateAttr()
    _loop: BaseAgentLoop = PrivateAttr()
    _private_tools: dict[int, Tool] = PrivateAttr(default_factory=dict)
    # Pydantic validates an agent again when it becomes a field of a model:
    # building it again would drop the tools added since.
    _built: bool = PrivateAttr(default=False)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("tools", mode="before")
    @classmethod
    def _agents_as_tools(cls, tools: Any) -> Any:
        if not isinstance(tools, list):
            return tools
        return [t.as_tool() if isinstance(t, BaseAgent) else t for t in tools]

    @model_validator(mode="after")
    def _build(self) -> BaseAgent:
        if self._built:
            return self
        # Copies, so the agent's own fields are not changed and a rebuild adds nothing twice.
        # After `_agents_as_tools` the list holds only tools.
        tools: list[Tool] = [
            *cast("list[Tool]", self.tools),
            *self._build_extensions(self),
        ]
        self._load_skills()
        self._registry = ToolRegistry()
        self._private_tools = {}
        for t in tools:
            self._register_tool(t)
        self._loop: BaseAgentLoop = self._make_loop()
        self._loop.agent_key = sha256(
            f"{self.name}\0{self.system_prompt}".encode()
        ).hexdigest()
        self._built = True
        return self

    def _register_tool(self, tool: Tool) -> None:
        """Register `tool` as bound to this agent, keeping it from subagents unless delegable."""
        # Binding may grant the tool access, as to the skills: not for a tool refused.
        self._registry.check(tool)
        # The tools of an agent built from another one were bound to that one.
        tool = tool._bound_from or tool
        origin: Tool = tool._method_of[0] if tool._method_of else tool
        origin = origin._bound_from or origin
        bound: Tool = tool.bind_to(self)
        if origin.delegable:
            self._registry.register(bound)
            return
        if bound is not tool:
            bound = bound.model_copy()
            bound._bound_from = tool
        before: set[int] = {id(t) for t in self._registry.tools}
        self._registry.register(bound)
        for t in self._registry.tools:
            if id(t) not in before:
                self._private_tools[id(t)] = t

    @property
    def readable_dirs(self) -> list[Path]:
        """Directories outside the workspace this agent's tools may read: its skills'."""
        return [skill.skill_dir for skill in self._skills]

    def delegable_tools(self) -> dict[str, Tool]:
        """The tools a `SubagentTool` can give to a subagent, by name."""
        return {
            t.name: t
            for t in self._registry.tools
            if t.name and id(t) not in self._private_tools
        }

    def hooked(self, call_tool: CallTool) -> CallTool:
        """`call_tool` wrapped in this agent's `wrap_tool_call` hooks."""
        return self._hook_layer.wrap_tool_call(call_tool)

    @abstractmethod
    def _make_loop(self) -> BaseAgentLoop:
        """Create and return the reasoning loop for this agent."""
        ...

    @property
    def system_message(self) -> Message:
        """Return this agent's system message, with skill discovery appended if present."""
        return self._system_message_with_skills(self.system_prompt)

    async def stream(
        self,
        state: State,
        *,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> AsyncGenerator[BaseEvent]:
        """
        Stream events for a single agent turn.

        Live `ContentDeltaEvent`s are interleaved before the terminal
        `ReasoningEvent`/`ToolCallingEvent`/`FinalAnswerEvent` they build up
        to. Three independent things can force the whole-event path instead,
        each for its own reason:

        - A registered hook needs the complete response to decide (see
          `HookLayer.is_stream_safe()` / `AgentHook.stream_safe`) — tokens
          already streamed to a client cannot be retracted.
        - Structured output's final coercion step never streams, since it
          may silently rewrite the raw text after the fact.
        - Over A2A, `ContentDeltaEvent`s are only forwarded to the wire when
          the executor was built with `stream_artifacts=True` — this
          method still emits them either way.

        Pass `response_schema` to request structured output on the
        `FinalAnswerEvent`. When provided, the final event content will be
        valid JSON matching that schema.

        Args:
            state: Current agent state, including message history and other
                execution context.
            max_steps: Maximum number of loop steps before stopping.
            ctx: Invocation context for the current run.
            response_schema: Schema for structured output on the
                `FinalAnswerEvent`.

        Yields:
            Event: Events produced during execution, including intermediate
            updates and the final answer event. Each event's `origin.agent`
            is set to this agent's name, and its `session_id` to the one of
            `ctx`, unless already set.
        """
        async with aclosing(
            stream_turn(
                self.name,
                self._hook_layer,
                self._loop,
                state,
                max_steps=max_steps,
                ctx=ctx,
                response_schema=response_schema,
            )
        ) as events:
            async for event in events:
                yield event

    @overload
    async def run(
        self,
        prompt: str | Sequence[BaseMessage] | State,
        *,
        state: State | None = None,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: None = None,
    ) -> RunResult[str]: ...

    @overload
    async def run[T: BaseModel](
        self,
        prompt: str | Sequence[BaseMessage] | State,
        *,
        state: State | None = None,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: type[T],
    ) -> RunResult[T]: ...

    async def run(
        self,
        prompt: str | Sequence[BaseMessage] | State,
        *,
        state: State | None = None,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> RunResult[Any]:
        """
        Run the agent on `prompt` and return its answer with how the run went.

        Example:

            result = await agent.run("What's the weather in Lugano?")
            print(result.output, result.usage)
            result = await agent.run("And tomorrow?", state=result.state)

        Args:
            prompt: The user's message, a list of messages, or a whole `State`.
                It is not changed: the conversation goes on in `result.state`.
            state: An earlier conversation to add `prompt` to, such as the
                `state` of the last result.
            max_steps: Maximum number of loop steps before stopping.
            ctx: Invocation context for the current run.
            response_schema: Schema of the answer: `result.output` is then an
                instance of it instead of text.

        Returns:
            The result, also when the run ended without an answer: see its
            `stop_reason`.

        Raises:
            pydantic.ValidationError: If the answer does not match `response_schema`.
        """
        current: State = run_state(prompt, state)
        with count_usage() as counter:
            stop_reason, text = await run_end(
                self.stream(
                    current,
                    max_steps=max_steps,
                    ctx=ctx,
                    response_schema=response_schema,
                )
            )
        output: Any = None
        if stop_reason == "answer":
            output = (
                response_schema.model_validate_json(text) if response_schema else text
            )
        return RunResult(
            stop_reason=stop_reason,
            state=current,
            usage=counter.total,
            question=text if stop_reason == "needs_input" else None,
            _output=output,
        )

    @overload
    def run_sync(
        self,
        prompt: str | Sequence[BaseMessage] | State,
        *,
        state: State | None = None,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: None = None,
    ) -> RunResult[str]: ...

    @overload
    def run_sync[T: BaseModel](
        self,
        prompt: str | Sequence[BaseMessage] | State,
        *,
        state: State | None = None,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: type[T],
    ) -> RunResult[T]: ...

    def run_sync(
        self,
        prompt: str | Sequence[BaseMessage] | State,
        *,
        state: State | None = None,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> RunResult[Any]:
        """
        Run the agent as `run()` does, from code that is not async.

        Raises:
            RuntimeError: If called from a thread with an active event loop.
        """
        return run_blocking(
            lambda: self.run(
                prompt,
                state=state,
                max_steps=max_steps,
                ctx=ctx,
                response_schema=response_schema,
            ),
            "run_sync() cannot be called while an event loop is already running. "
            "Use `await run(...)` instead.",
        )

    async def ainvoke(
        self,
        state: State,
        *,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> str:
        """
        Run a single agent turn and return the final answer.

        This is the asynchronous counterpart to `invoke`. Internally, it
        consumes `stream()` and returns the content of the `FINAL_ANSWER`
        event.

        Pass `response_schema` to request structured output on the
        `FINAL_ANSWER` event. When provided, the returned string will contain
        valid JSON matching that schema.

        Args:
            state: Current agent state, including message history and other
                execution context.
            max_steps: Maximum number of loop steps before stopping.
            ctx: Invocation context for the current run.
            response_schema: Schema for structured output on the
                `FinalAnswerEvent`.

        Returns:
            The content of the `FinalAnswerEvent`.

        Raises:
            NoAnswerError: If the run used all its steps, or a tool asked the
                user something.
        """
        stop_reason, text = await run_end(
            self.stream(
                state,
                max_steps=max_steps,
                ctx=ctx,
                response_schema=response_schema,
            )
        )
        if stop_reason != "answer":
            raise NoAnswerError(stop_reason, text or None)
        return text

    def invoke(
        self,
        state: State,
        *,
        max_steps: int = 10,
        ctx: InvocationContext | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> str:
        """
        Run a single agent turn and return the final answer.

        This is the synchronous counterpart to `ainvoke`. Internally, it runs
        the asynchronous invocation path and returns the content of the
        `FinalAnswerEvent`.

        Pass `response_schema` to request structured output on the
        `FinalAnswerEvent`. When provided, the returned string will contain
        valid JSON matching that schema.

        Args:
            state: Current agent state, including message history and other
                execution context.
            max_steps: Maximum number of loop steps before stopping.
            ctx: Invocation context for the current run.
            response_schema: Schema for structured output on the
                `FinalAnswerEvent`.

        Returns:
            The content of the `FinalAnswerEvent`.

        Raises:
            NoAnswerError: If the run used all its steps, or a tool asked the
                user something.
            RuntimeError: If called from a thread with an active event loop.
        """
        return run_blocking(
            lambda: self.ainvoke(
                state,
                max_steps=max_steps,
                ctx=ctx,
                response_schema=response_schema,
            ),
            "invoke() cannot be called while an event loop is already running. "
            "Use `await ainvoke(...)` instead.",
        )

    def as_tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        max_steps: int = 10,
    ) -> Tool:
        """
        Return this agent as a tool of another agent.

        Each call runs the agent on a new conversation that holds only the
        task, and returns only its final answer: the files it reads and the
        tools it calls stay out of the caller's conversation. The caller's
        `InvocationContext` is passed on, so the run shares the session and
        the trace. An agent put in the `tools` of another agent becomes this
        tool with the default settings.

        Example:

            explorer = Agent(name="explorer", description="Searches the code base.",
                             system_prompt="...", llm=llm, tools=[FilesystemTool()])
            lead = Agent(name="lead", system_prompt="...", llm=llm,
                         tools=[explorer])  # or explorer.as_tool(max_steps=20)

        Args:
            name: Tool name, by default the agent's name. Providers accept only
                letters, digits, `_` and `-`.
            description: Tool description, by default the agent's description.
            max_steps: Step budget of each run.

        Returns:
            A tool with one argument, `message`, as `A2AAgentTool`.

        Raises:
            ValueError: The agent was built with `planning=True`; only the
                agent that talks to the user keeps a plan. Or the tool name is
                not one providers accept.
        """
        return agent_as_tool(
            self, name=name, description=description, max_steps=max_steps
        )

    @abstractmethod
    def add_tool(self, tool: Tool | BaseAgent) -> None:
        """Register a tool with the agent; an agent is added as its `as_tool()`."""
        ...

    @property
    def registry(self) -> ToolRegistry:
        """Return the tool registry for this agent."""
        return self._registry
