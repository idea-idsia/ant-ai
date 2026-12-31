from __future__ import annotations

import inspect
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Self, cast

from pydantic import BaseModel, ConfigDict, Field

from ant_ai.agent.base import BaseAgent
from ant_ai.core.events import (
    BaseEvent,
    CompletedEvent,
    EventOrigin,
    StartEvent,
    UpdateEvent,
)
from ant_ai.core.message import BaseMessage, Message
from ant_ai.core.types import InvocationContext, State
from ant_ai.observer import obs
from ant_ai.steps.tracing import workflow_span

START = "START"
END = "END"

type NodeYield = BaseEvent | State
"""What a node can yield"""

type NodeResult = AsyncIterator[NodeYield]
"""What a node can yield when it is awaited"""

type NodeAction[S: State] = Callable[
    [BaseAgent, S, InvocationContext | None],
    NodeResult | S | None | Awaitable[NodeResult | S | None],
]
"""Interface for the nodes in the Workflow.

A node is either an async generator yielding events and states (the last
yielded state replaces the run state), or a function or coroutine returning
the new state, or None to keep the current one.
"""

type RouterAction[S: State] = Callable[
    [BaseAgent, S, InvocationContext | None],
    str | Awaitable[str],
]
"""Interface for a conditional edge in the Workflow"""


@dataclass
class _RunState[S: State]:
    """Mutable execution context for a single workflow run."""

    state: S
    step: int = 0


def _final_content(state: State) -> str | None:
    return state.last_message.content if state.messages else None


def _final_answer(state: State) -> str | None:
    if not state.messages:
        return None
    last: BaseMessage = state.last_message
    return last.content if type(last) is Message and last.role == "assistant" else None


async def _maybe_await(x: Any) -> Any:
    if inspect.isawaitable(x):
        return await cast(Awaitable[Any], x)
    return x


class Workflow[StateT: State = State](BaseModel):
    """Graph that orchestrates agent behaviour across a sequence of nodes.

    State, Agent, and `InvocationContext` flow between nodes on each step.
    Supports static edges and conditional (router) edges.

    Example:
        Define a custom state and wire a simple counter graph:

        ```python
        from ant_ai.core.types import State
        from ant_ai.workflow import END, START, Workflow

        class CountState(State):
            count: int = 0

        async def increment(agent, state: CountState, ctx):
            state.count += 1
            yield state

        wf = (
            Workflow(state=CountState)
            .add_node("increment", increment)
            .add_edge(START, "increment")
            .add_edge("increment", END)
        )

        result: CountState = await wf.ainvoke(agent)
        print(result.count)  # 1
        ```
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    state: type[StateT] = Field(
        default=State, description="The type of the state for this workflow."
    )  # type: ignore
    nodes: dict[str, NodeAction[StateT]] = Field(default_factory=dict)
    edges: dict[str, str] = Field(default_factory=dict)
    conditional_edges: dict[str, RouterAction[StateT]] = Field(default_factory=dict)
    max_steps: int = Field(
        default=100,
        description="Hard cap on graph traversal steps.",
    )

    @classmethod
    def of_agent(cls, *, max_steps: int = 10) -> Self:
        """Return a workflow with one node, which runs the agent once.

        The A2A and ACP servers use it when they are given no workflow.

        Args:
            max_steps: The step limit of the agent's run, as in `agent.stream()`.
                The workflow's own `max_steps` field limits graph steps instead.
        """

        async def run(
            agent: BaseAgent, state: StateT, ctx: InvocationContext | None
        ) -> NodeResult:
            async for event in agent.stream(state, max_steps=max_steps, ctx=ctx):
                yield event
            yield state

        workflow = cls()
        workflow.add_node("run", run).add_edge(START, "run").add_edge("run", END)
        return workflow

    def add_node(self, name: str, action: NodeAction[StateT]) -> Workflow[StateT]:
        if name.upper() in (START, END):
            raise ValueError(f"'{name}' is reserved.")
        if name in self.nodes:
            raise ValueError(f"Node '{name}' already exists.")
        if not callable(action):
            raise TypeError("Node action must be callable.")
        self.nodes[name] = action
        return self

    def add_edge(self, src: str, dst: str) -> Workflow[StateT]:
        if src in self.conditional_edges:
            raise ValueError("Cannot mix static and conditional edges.")

        self._validate_src_node(src)
        self._validate_dst_node(dst)

        self.edges[src] = dst
        return self

    def add_conditional_edge(
        self, src: str, router: RouterAction[StateT]
    ) -> Workflow[StateT]:
        if not callable(router):
            raise TypeError("Router must be callable.")
        if src in self.edges:
            raise ValueError("Cannot mix static and conditional edges.")

        self._validate_src_node(src)
        self.conditional_edges[src] = router
        return self

    def _validate_src_node(self, name: str) -> None:
        if name == END:
            raise ValueError(f"'{END}' cannot have an outgoing edge.")
        if name != START and name not in self.nodes:
            raise ValueError(f"Unknown node '{name}'.")
        if name in self.edges or name in self.conditional_edges:
            raise ValueError(f"Node '{name}' already has an outgoing edge.")

    def _validate_dst_node(self, name: str) -> None:
        if name == START:
            raise ValueError("Cannot route back to START.")
        if name != END and name not in self.nodes:
            raise ValueError(f"Unknown node '{name}'.")

    def check(self) -> None:
        """Validate the workflow graph structure.

        Raises ValueError listing all structural problems found.
        Call this after constructing the graph to catch mistakes before the
        first invocation.
        """
        errors: list[str] = []

        if START not in self.edges and START not in self.conditional_edges:
            errors.append("START must have an outgoing edge.")

        for name in self.nodes:
            if name not in self.edges and name not in self.conditional_edges:
                errors.append(f"Node '{name}' has no outgoing edge (dead end).")

        if END not in self.edges.values() and not self.conditional_edges:
            errors.append("END is unreachable; no edge leads to it.")

        reachable = self._reachable_nodes()
        for name in self.nodes:
            if name not in reachable:
                errors.append(f"Node '{name}' is unreachable from START.")

        if errors:
            raise ValueError(
                "Invalid workflow graph:\n" + "\n".join(f"  - {e}" for e in errors)
            )

    def _reachable_nodes(self) -> set[str]:
        visited: set[str] = set()
        queue: list[str] = [START]
        while queue:
            current = queue.pop()
            if current in visited or current == END:
                continue
            visited.add(current)
            if current in self.edges:
                queue.append(self.edges[current])
            elif current in self.conditional_edges:
                # Router can return any registered node at runtime.
                queue.extend(self.nodes)
        return visited

    async def _next(
        self,
        agent: BaseAgent,
        state: StateT,
        ctx: InvocationContext | None,
        current: str,
        run_step: int = 0,
    ) -> str:
        if current in self.conditional_edges:
            router = self.conditional_edges[current]
            router_name = getattr(router, "__name__", f"{current}_router")
            await obs.event(
                "node.start", node=router_name, run_step=run_step, input=current
            )
            nxt: str = await _maybe_await(router(agent, state, ctx))
            if not isinstance(nxt, str) or not nxt:
                raise RuntimeError("Router must return a non-empty str.")
            if nxt == START:
                raise RuntimeError("Cannot route back to START.")
            if nxt != END and nxt not in self.nodes:
                raise RuntimeError(f"Unknown node '{nxt}'.")
            await obs.event("node.edge.router", src=current, dst=nxt)
            await obs.event("node.end", node=router_name, run_step=run_step, output=nxt)
            return nxt

        if current in self.edges:
            nxt = self.edges[current]
            await obs.event("node.edge.static", src=current, dst=nxt)
            return nxt

        raise RuntimeError(f"No outgoing edge from '{current}'.")

    async def _run_node(
        self,
        agent: BaseAgent,
        run: _RunState[StateT],
        ctx: InvocationContext | None,
        node: str,
    ) -> AsyncGenerator[BaseEvent]:
        action: NodeAction[StateT] | None = self.nodes.get(node)
        if action is None:
            raise RuntimeError(f"Unknown node '{node}'.")

        yield UpdateEvent(
            origin=EventOrigin(layer="workflow", node=node, run_step=run.step),
            content=f"Starting action '{node}'",
        )

        with obs.bind(node=node):
            node_input = run.state.messages[-1].content if run.state.messages else None
            await obs.event(
                "node.start", node=node, run_step=run.step, input=node_input
            )

            try:
                result: NodeResult | StateT | None = await _maybe_await(
                    action(agent, run.state, ctx)
                )

                if isinstance(result, AsyncIterator):
                    async for item in result:
                        if isinstance(item, BaseEvent):
                            if item.origin.node is None:
                                item.origin.node = node
                            yield item
                        elif isinstance(item, self.state):
                            run.state = item
                        else:
                            raise RuntimeError(f"Invalid yield from node '{node}'.")
                else:
                    if result is not None and not isinstance(result, self.state):
                        raise RuntimeError(f"Invalid return from node '{node}'.")
                    if result is not None:
                        run.state = result

            except Exception as exc:
                await obs.exception("node.error", exc, node=node, run_step=run.step)
                raise

            node_output = run.state.messages[-1].content if run.state.messages else None
            await obs.event(
                "node.end", node=node, run_step=run.step, output=node_output
            )

        yield UpdateEvent(
            origin=EventOrigin(layer="workflow", node=node, run_step=run.step),
            content=f"Completed action '{node}'",
        )

    async def _arun(
        self,
        agent: BaseAgent,
        *,
        ctx: InvocationContext | None,
        start_at: str,
        run: _RunState[StateT],
    ) -> AsyncGenerator[BaseEvent]:
        self.check()

        current: str = start_at

        trace: dict[str, Any] = ctx.trace_attributes() if ctx else {"session_id": None}
        session_id = ctx.session_id if ctx else None
        with obs.bind(
            **trace,
            agent_name=agent.name,
            user_input=run.state.last_message if run.state.messages else None,
        ):
            async with workflow_span(agent.name):
                await obs.event(
                    "workflow.start",
                    **trace,
                    agent_name=agent.name,
                    input=[
                        {"role": m.role, "content": m.content}
                        for m in run.state.messages
                    ],
                    start_at=start_at,
                    max_steps=self.max_steps,
                )

                yield StartEvent(
                    origin=EventOrigin(
                        layer="workflow", node=current, run_step=run.step
                    ),
                    content="Workflow started",
                    session_id=session_id,
                )

                while True:
                    if current == END:
                        final_content = _final_content(run.state)
                        await obs.event(
                            "workflow.end",
                            steps=run.step,
                            finish_reason="completed",
                            output=final_content,
                        )
                        yield CompletedEvent(
                            origin=EventOrigin(
                                layer="workflow", node=current, run_step=run.step
                            ),
                            content=final_content or "Workflow completed",
                            answer=_final_answer(run.state),
                            session_id=session_id,
                        )
                        return

                    if run.step >= self.max_steps:
                        await obs.event(
                            "workflow.max_steps",
                            steps=run.step,
                            max_steps=self.max_steps,
                            finish_reason="max_steps",
                            output=_final_content(run.state),
                        )
                        raise RuntimeError("Max steps exceeded.")

                    if current != START:
                        run.step += 1
                        async for ev in self._run_node(agent, run, ctx, current):
                            if ev.session_id is None:
                                ev.session_id = session_id
                            yield ev

                    current = await self._next(agent, run.state, ctx, current, run.step)

    async def ainvoke(
        self,
        agent: BaseAgent,
        *,
        ctx: InvocationContext | None = None,
        start_at: str = START,
        state: StateT | None = None,
    ) -> StateT:
        run = _RunState(state=state or self.state())
        async for _ in self._arun(agent, ctx=ctx, start_at=start_at, run=run):
            pass
        return run.state

    def stream(
        self,
        agent: BaseAgent,
        *,
        ctx: InvocationContext | None = None,
        start_at: str = START,
        state: StateT | None = None,
    ) -> AsyncIterator[BaseEvent]:
        run = _RunState(state=state or self.state())
        return self._arun(agent, ctx=ctx, start_at=start_at, run=run)

    def create_state(self, *, messages: list[BaseMessage] | None = None) -> StateT:
        return self.state(messages=messages or [])


def workflow_or_default(workflow: Any) -> Any:
    """Return `workflow`, or `Workflow.of_agent()` if it is None."""
    return Workflow.of_agent() if workflow is None else workflow
