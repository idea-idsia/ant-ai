from __future__ import annotations

import pytest

from ant_ai.llm.integrations.lite_llm import LiteLLMChat
from ant_ai.llm.integrations.openai_llm import OpenAIChat
from tests.unit.llm.support import Backend, install_litellm, install_openai


@pytest.fixture
def litellm_backend(monkeypatch: pytest.MonkeyPatch) -> Backend:
    return install_litellm(monkeypatch, LiteLLMChat(model="m"))


@pytest.fixture
def openai_backend(monkeypatch: pytest.MonkeyPatch) -> Backend:
    return install_openai(monkeypatch, OpenAIChat(model="m", api_key="dummy"))


@pytest.fixture(params=["litellm", "openai"])
def backend(request: pytest.FixtureRequest) -> Backend:
    return request.getfixturevalue(f"{request.param}_backend")
