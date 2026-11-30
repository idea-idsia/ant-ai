import json

import pytest

from ant_ai.core.message import Message
from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from ant_ai.tools.registry import ToolRegistry
from ant_ai.tools.tool import Tool

pytestmark = [pytest.mark.vllm, pytest.mark.external]

MODEL = "hosted_vllm/Qwen/Qwen2.5-0.5B-Instruct"


def test_vllm_answers():
    llm = LiteLLMChat(model=MODEL)
    response = llm.invoke(
        [
            Message(role="system", content="You are a helpful assistant."),
            Message(role="user", content="What is the capital of France?"),
        ]
    )
    assert response.message.role == "assistant"
    assert "Paris" in (response.message.content or "")


def test_vllm_calls_a_registered_tool():
    class Calculator(Tool):
        def sum(self, a: int, b: int) -> int:
            """Add two integers."""
            return a + b

    llm = LiteLLMChat(model=MODEL)
    response = llm.invoke(
        [Message(role="user", content="Use the tool to add 123 and 456.")],
        tools=ToolRegistry(tools=[Calculator()]).to_serialized(),
    )
    [tool_call] = response.tool_calls
    assert tool_call.function.name == "Calculator_sum"
    assert json.loads(tool_call.function.arguments) == {"a": 123, "b": 456}
