from __future__ import annotations

import pytest

from tests.integration.support import ScriptedLiteLLM


@pytest.fixture
def scripted_llm(monkeypatch: pytest.MonkeyPatch) -> ScriptedLiteLLM:
    """Routes litellm completions to a dispatch function the test installs."""
    return ScriptedLiteLLM(monkeypatch)
