from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ant_ai.observer import obs
from ant_ai.steps.usage import record_usage

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from ant_ai.core.message import BaseMessage
    from ant_ai.core.response import ChatLLMResponse
    from ant_ai.llm.protocol import ChatLLM


def generation_span(
    llm: ChatLLM,
    llm_input: list[BaseMessage],
    metadata: dict[str, Any],
    *,
    stream: bool = False,
) -> AbstractAsyncContextManager[Any]:
    """The span of one call of `llm` on `llm_input`."""
    return obs.span(
        getattr(llm, "model", "llm"),
        as_type="generation",
        model=getattr(llm, "model", None),
        input=llm_input,
        metadata=metadata,
        provider=getattr(llm, "provider", None),
        stream=stream or None,
        output_type="json" if metadata.get("has_response_format") else None,
    )


def record_response(span: Any, response: ChatLLMResponse) -> None:
    """Record a whole `response` on its generation span, and its usage on the run."""
    tool_calls = response.tool_calls or []
    fields: dict[str, Any] = {
        "output": response.message.content or "",
        "tool_calls": tool_calls,
        "metadata": {"tool_call_count": len(tool_calls)},
    }
    model = getattr(response, "model", None)
    if model is not None:
        fields["model"] = model
    if response.usage is not None:
        fields["usage"] = response.usage
    record_usage(response.usage)
    span.update(**fields)


def agent_span(agent_name: str) -> AbstractAsyncContextManager[Any]:
    """The span of one agent turn."""
    return obs.span(agent_name, as_type="invoke_agent")


def workflow_span(agent_name: str) -> AbstractAsyncContextManager[Any]:
    """The span of one workflow run."""
    return obs.span(agent_name, as_type="invoke_workflow")


def tool_span(
    tool_name: str, args: dict[str, Any], tool_call_id: str
) -> AbstractAsyncContextManager[Any]:
    """The span of one tool call."""
    return obs.span(
        tool_name,
        as_type="tool",
        input=args,
        metadata={"tool_call_id": tool_call_id},
    )
