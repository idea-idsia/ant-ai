from __future__ import annotations

from typing import Any

import pytest

from ant_ai.core.types import InvocationContext
from ant_ai.memory.backends.mem0 import Mem0Memory
from ant_ai.tools.registry import ToolRegistry

ALICE = InvocationContext(session_id="s1", user_id="alice")
BOB = InvocationContext(session_id="s1", user_id="bob")
SESSION_ONLY = InvocationContext(session_id="s1")


class FakeMem0Client:
    """Stands in for `mem0.AsyncMemoryClient`: keeps records per scope filter."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.records: dict[tuple, list[dict]] = {}

    async def add(self, messages: list[dict], **scope: str) -> None:
        bucket = self.records.setdefault(tuple(scope.items()), [])
        bucket.extend({"memory": m["content"], "role": m["role"]} for m in messages)

    async def search(self, query: str, *, options: Any) -> dict:
        found = self.records.get(tuple(options.filters.items()), [])
        return {"results": found[: options.top_k]}


@pytest.fixture
def mem0(monkeypatch: pytest.MonkeyPatch) -> Mem0Memory:
    monkeypatch.setattr("ant_ai.memory.backends.mem0.AsyncMemoryClient", FakeMem0Client)
    return Mem0Memory(api_key="test-key")


async def test_facts_are_kept_per_user_or_else_per_session(mem0: Mem0Memory):
    assert await mem0.add(["likes rust", "", "lives in Zurich"], ctx=ALICE) == (
        "Saved 2 fact(s) to memory."
    )
    await mem0.add(["session note"], ctx=SESSION_ONLY)

    assert await mem0.search("preferences", ctx=ALICE) == [
        "likes rust",
        "lives in Zurich",
    ]
    assert await mem0.search("preferences", ctx=BOB) == []
    assert await mem0.search("preferences", ctx=SESSION_ONLY) == ["session note"]
    assert mem0._client.records[(("user_id", "alice"),)][0]["role"] == "system"


async def test_search_returns_at_most_top_k_non_empty_memories(mem0: Mem0Memory):
    mem0.top_k = 3
    mem0._client.records[(("user_id", "alice"),)] = [
        {"memory": "a"},
        {"memory": ""},
        {"id": "no-memory"},
        {"memory": "d"},
    ]

    assert await mem0.search("q", ctx=ALICE) == ["a"]


async def test_adding_nothing_saves_nothing(mem0: Mem0Memory):
    assert await mem0.add(["", ""], ctx=ALICE) == "Nothing to save."
    assert mem0._client.records == {}


@pytest.mark.parametrize(
    "use",
    [lambda m: m.search("query"), lambda m: m.add(["likes rust"])],
    ids=["search", "add"],
)
async def test_unscoped_calls_are_refused(mem0: Mem0Memory, use):
    with pytest.raises(ValueError, match="requires scoping information"):
        await use(mem0)


@pytest.mark.parametrize(
    ("options", "client_kwargs"),
    [({"api_key": "k"}, {"api_key": "k"}), ({}, {})],
    ids=["explicit-key", "key-from-environment"],
)
def test_client_is_built_with_the_given_key(monkeypatch, options, client_kwargs):
    monkeypatch.setattr("ant_ai.memory.backends.mem0.AsyncMemoryClient", FakeMem0Client)
    assert Mem0Memory(**options)._client.kwargs == client_kwargs


def test_registered_as_search_and_add_tools(mem0: Mem0Memory):
    registry = ToolRegistry([mem0])

    assert {t["function"]["name"] for t in registry.to_serialized()} == {
        "Mem0Memory_search",
        "Mem0Memory_add",
    }
    for name in ("Mem0Memory_search", "Mem0Memory_add"):
        assert registry[name].wants_context is True
        assert "ctx" not in registry[name].parameters["properties"]
