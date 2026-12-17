"""Translates observer fields into the OpenTelemetry GenAI semantic conventions.

The conventions are still in development, so every name they define is kept here:
https://github.com/open-telemetry/semantic-conventions-genai
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from ant_ai.core.message import ToolCallMessage, ToolCallResultMessage

if TYPE_CHECKING:
    from collections.abc import Collection

    from ant_ai.core.message import BaseMessage, ToolCall
    from ant_ai.core.response import TokenUsage

CHAT = "chat"
EXECUTE_TOOL = "execute_tool"
INVOKE_AGENT = "invoke_agent"
INVOKE_WORKFLOW = "invoke_workflow"
INVOCATIONS = frozenset({INVOKE_AGENT, INVOKE_WORKFLOW})

_OPERATIONS = {
    "generation": CHAT,
    "tool": EXECUTE_TOOL,
    INVOKE_AGENT: INVOKE_AGENT,
    INVOKE_WORKFLOW: INVOKE_WORKFLOW,
}

_ATTRIBUTES = {
    "session_id": "gen_ai.conversation.id",
    "user_id": "user.id",
    "agent_name": "gen_ai.agent.name",
    "model": "gen_ai.request.model",
    "response_model": "gen_ai.response.model",
    "stream": "gen_ai.request.stream",
    "output_type": "gen_ai.output.type",
    "tool_call_id": "gen_ai.tool.call.id",
}

# LiteLLM's provider names that differ from the well-known ones.
_PROVIDERS = {
    "azure": "azure.ai.openai",
    "azure_ai": "azure.ai.inference",
    "bedrock": "aws.bedrock",
    "bedrock_converse": "aws.bedrock",
    "gemini": "gcp.gemini",
    "moonshot": "moonshot_ai",
    "vertex_ai": "gcp.vertex_ai",
    "watsonx": "ibm.watsonx.ai",
    "xai": "x_ai",
}

_CONTENT = frozenset({"input", "output", "user_input", "tool_calls"})
_HANDLED_ELSEWHERE = frozenset({"as_type", "usage", "level", "status_message"})


def operation(as_type: str | None) -> str | None:
    """The `gen_ai.operation.name` of a span type, or None for a custom span."""
    return _OPERATIONS.get(as_type or "")


def span_name(op: str | None, name: str, fields: dict[str, Any]) -> str:
    """The name of a span: its operation followed by what it acts on."""
    if op is None:
        return name
    target = fields.get("model") if op == CHAT else name
    return f"{op} {target}" if target else op


def operation_attributes(op: str | None, name: str) -> dict[str, Any]:
    if op is None:
        return {}
    attributes: dict[str, Any] = {"gen_ai.operation.name": op}
    if op == EXECUTE_TOOL:
        attributes |= {"gen_ai.tool.name": name, "gen_ai.tool.type": "function"}
    return attributes


def attributes(fields: dict[str, Any]) -> dict[str, Any]:
    """The attributes of `fields`, without the message content.

    A field the conventions do not name goes under `ant_ai.`.
    """
    result: dict[str, Any] = {}
    for key, value in fields.items():
        if value in (None, "") or key in _CONTENT or key in _HANDLED_ELSEWHERE:
            continue
        if key == "metadata" and isinstance(value, dict):
            result |= attributes(value)
        elif key == "provider":
            result["gen_ai.provider.name"] = _PROVIDERS.get(value, value)
        else:
            name = _ATTRIBUTES.get(key) or (key if "." in key else f"ant_ai.{key}")
            result[name] = (
                value if isinstance(value, (str, bool, int, float)) else str(value)
            )
    return result


def usage_attributes(usage: TokenUsage) -> dict[str, int]:
    result = {
        "gen_ai.usage.input_tokens": usage.input_tokens,
        "gen_ai.usage.output_tokens": usage.output_tokens,
    }
    if usage.cache_read_tokens:
        result["gen_ai.usage.cache_read.input_tokens"] = usage.cache_read_tokens
    if usage.reasoning_tokens:
        result["gen_ai.usage.reasoning.output_tokens"] = usage.reasoning_tokens
    return result


def content_attributes(op: str | None, fields: dict[str, Any]) -> dict[str, Any]:
    """The prompts, replies, tool arguments and tool results among `fields`."""
    result: dict[str, Any] = {}
    given, output = fields.get("input"), fields.get("output")
    if op == CHAT:
        if given is not None:
            result["gen_ai.input.messages"] = [_message(m) for m in given]
        if output is not None:
            result["gen_ai.output.messages"] = [
                _reply(output, fields.get("tool_calls") or ())
            ]
    elif op == EXECUTE_TOOL:
        if given is not None:
            result["gen_ai.tool.call.arguments"] = given
        if output is not None:
            result["gen_ai.tool.call.result"] = {"value": output}
    else:
        result = {
            f"ant_ai.{key}": str(fields[key])
            for key in ("input", "output")
            if fields.get(key) is not None
        }
    return result


def _parts(text: str | None, tool_calls: Collection[ToolCall]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = [{"type": "text", "content": text}] if text else []
    for call in tool_calls:
        parts.append(
            {
                "type": "tool_call",
                "id": call.id,
                "name": call.function.name,
                "arguments": _arguments(call.function.arguments),
            }
        )
    return parts


def _arguments(raw: str) -> Any:
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return raw


def _message(message: BaseMessage) -> dict[str, Any]:
    if isinstance(message, ToolCallResultMessage):
        parts = [
            {
                "type": "tool_call_response",
                "id": message.tool_call_id,
                "response": message.content or "",
            }
        ]
    else:
        calls = message.tool_calls if isinstance(message, ToolCallMessage) else ()
        parts = _parts(message.content, calls)
    return {"role": message.role, "parts": parts}


def _reply(text: str, tool_calls: Collection[ToolCall]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "parts": _parts(text, tool_calls),
        "finish_reason": "tool_call" if tool_calls else "stop",
    }
