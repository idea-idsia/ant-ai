from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

from ant_ai.core.message import ToolCallResultMessage
from ant_ai.core.result import ClarificationNeededOutput
from ant_ai.observer import obs
from ant_ai.steps.tracing import tool_span
from ant_ai.tools.tool import current_tool_call, serialize_result

if TYPE_CHECKING:
    from ant_ai.core.message import ToolCall
    from ant_ai.core.types import InvocationContext
    from ant_ai.hooks import HookLayer, ToolCallOutcome
    from ant_ai.tools.registry import ToolRegistry
    from ant_ai.tools.tool import Tool


def parse_args(args_str: str, tool_name: str) -> dict[str, Any]:
    """Parse a JSON arguments string into a dict.

    Args:
        args_str: Raw JSON string from the tool call function arguments.
        tool_name: Name of the tool, used in the error message if parsing fails.

    Returns:
        Parsed arguments as a dict. Returns an empty dict for empty input.

    Raises:
        ValueError: If `args_str` is not valid JSON or not a JSON object.
    """
    if not args_str:
        return {}
    try:
        result = json.loads(args_str)
        if isinstance(result, dict):
            return result
    except Exception:
        pass
    raise ValueError(
        f"Could not parse arguments for tool '{tool_name}' as JSON: {args_str!r}"
    )


def _describe(error: BaseException) -> str:
    # Some exceptions, such as TimeoutError, usually have no message.
    return str(error) or type(error).__name__


def _error(tool_name: str, tool_call_id: str, message: str) -> ToolCallResultMessage:
    return ToolCallResultMessage(
        name=tool_name,
        tool_call_id=tool_call_id,
        content=f"ERROR: {message}",
        is_error=True,
    )


async def run_tool_call(
    registry: ToolRegistry,
    tool_call: ToolCall,
    ctx: InvocationContext | None,
) -> ToolCallResultMessage | ClarificationNeededOutput:
    """Execute a single tool call and return its result or a clarification request.

    Args:
        registry: The tools the call can name.
        tool_call: The tool call to execute, including name and arguments.
        ctx: Invocation context, or None if not available.

    Returns:
        A `ToolCallResultMessage` with the serialized result, or a
        `ClarificationNeededOutput` if the tool needs human input.
    """
    tool_name: str = getattr(tool_call.function, "name", "<unknown>")
    tool_call_id: str = getattr(tool_call, "id", "<unknown>")

    if tool_name not in registry:
        return _error(
            tool_name, tool_call_id, f"Tool '{tool_name}' not found in registry."
        )

    try:
        parsed_args: dict[str, Any] = parse_args(
            tool_call.function.arguments or "", tool_name
        )
    except ValueError as exc:
        return _error(tool_name, tool_call_id, _describe(exc))

    tool: Tool = registry[tool_name]
    token = current_tool_call.set(tool_call)
    try:
        async with tool_span(tool_name, parsed_args, tool_call_id) as span:
            call_kwargs: dict[str, Any] = tool._validated_args(parsed_args)
            if tool.wants_context:
                call_kwargs = {**call_kwargs, "ctx": ctx}
            res: Any = await tool.ainvoke(**call_kwargs)
            if isinstance(res, ClarificationNeededOutput):
                return ClarificationNeededOutput(
                    question=res.question,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                )
            span.update(output=serialize_result(res))
            serialized: str = tool._output_for_model(res, parsed_args)
        return ToolCallResultMessage(
            name=tool_name,
            tool_call_id=tool_call_id,
            content=serialized,
        )
    except Exception as exc:
        return _error(tool_name, tool_call_id, _describe(exc))
    finally:
        current_tool_call.reset(token)


async def run_hooked_call(
    registry: ToolRegistry,
    hooks: HookLayer,
    tool_call: ToolCall,
    ctx: InvocationContext | None,
) -> ToolCallOutcome:
    """Execute a tool call through its `wrap_tool_call` hooks.

    Args:
        registry: The tools the call can name.
        hooks: The hooks to run around it.
        tool_call: The tool call the model made.
        ctx: Invocation context, or None if not available.

    Returns:
        What the hooks return, with the id and tool name of `tool_call`, or an
        error result if one of them raised or returned something invalid.
    """
    name, call_id = tool_call.function.name, tool_call.id

    async def run(
        call: ToolCall, ctx: InvocationContext | None
    ) -> ToolCallResultMessage | ClarificationNeededOutput:
        # A trace or a permission request must name the call the model made.
        return await run_tool_call(
            registry, call.model_copy(update={"id": call_id}), ctx
        )

    # Hooks see the current call too, e.g. to ask the user's permission for it.
    token = current_tool_call.set(tool_call)
    try:
        # A copy, since a hook that edits the call must not edit the conversation.
        outcome = await hooks.wrap_tool_call(run)(tool_call.model_copy(deep=True), ctx)
        # Validated again: `model_copy(update=...)` lets a hook set any value.
        if isinstance(outcome, ToolCallResultMessage):
            return ToolCallResultMessage.model_validate(
                {**dict(outcome), "tool_call_id": call_id, "name": name}
            )
        if isinstance(outcome, ClarificationNeededOutput):
            return ClarificationNeededOutput.model_validate(
                {**dict(outcome), "tool_call_id": call_id, "tool_name": name}
            )
        raise TypeError(
            "wrap_tool_call must return a ToolCallResultMessage or a "
            f"ClarificationNeededOutput, got {type(outcome).__name__}"
        )
    except (Exception, asyncio.CancelledError) as exc:
        task = asyncio.current_task()
        if isinstance(exc, asyncio.CancelledError) and task and task.cancelling():
            raise
        message: str = _describe(exc)
        # An event, not an exception: refusing a call must not fail the agent's span.
        await obs.event("hook.error", tool=name, tool_call_id=call_id, error=message)
        return _error(name, call_id, message)
    finally:
        current_tool_call.reset(token)
