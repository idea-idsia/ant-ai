from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ant_ai.agent.agent import Agent
from ant_ai.core.message import Message, ToolCallResultMessage
from ant_ai.core.types import InvocationContext, State
from ant_ai.memory.backends.file import FileMemory
from ant_ai.tools import ToolError
from ant_ai.tools.registry import ToolRegistry
from tests.fakes import ScriptedLLM, call

S1 = InvocationContext(session_id="s1")
S2 = InvocationContext(session_id="s2")


@pytest.fixture()
def memory_path(tmp_path: Path) -> Path:
    return tmp_path / "state" / "MEMORY.md"


@pytest.fixture()
def memory(memory_path: Path) -> FileMemory:
    return FileMemory(path=memory_path)


def saved(memory_path: Path, text: str) -> None:
    memory_path.parent.mkdir(exist_ok=True)
    memory_path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    "content", [None, "", "\n  \n"], ids=["missing", "empty", "blank"]
)
def test_read_with_nothing_saved_says_so(
    memory: FileMemory, memory_path: Path, content
) -> None:
    if content is not None:
        saved(memory_path, content)
    assert memory.read() == "No memories saved yet."


def test_read_returns_the_whole_file(memory: FileMemory, memory_path: Path) -> None:
    saved(memory_path, "# Memory\n\n- likes tea\n")
    assert memory.read() == "# Memory\n\n- likes tea\n"


def test_write_creates_the_file_and_its_directories(
    memory: FileMemory, memory_path: Path
) -> None:
    assert memory.write("- likes tea\n") == "Memory saved."
    assert memory_path.read_text(encoding="utf-8") == "- likes tea\n"


def test_write_replaces_the_whole_file(memory: FileMemory, memory_path: Path) -> None:
    saved(memory_path, "- likes tea\n")
    memory.read()
    memory.write("- likes coffee\n")
    assert memory.read() == "- likes coffee\n"


def test_write_with_nothing_clears_the_memory(memory: FileMemory) -> None:
    memory.write("- likes tea\n")
    assert memory.write("") == "Memory cleared."
    assert memory.read() == "No memories saved yet."


# --- a write needs a read of the memory as it is -----------------------------


def test_write_without_a_read_is_refused(memory: FileMemory, memory_path: Path) -> None:
    saved(memory_path, "- likes tea\n")
    with pytest.raises(ToolError, match="read it, then write it again"):
        memory.write("- likes coffee\n", ctx=S1)
    assert memory_path.read_text(encoding="utf-8") == "- likes tea\n"


def test_writes_after_one_read_are_allowed(memory: FileMemory) -> None:
    memory.write("- likes tea\n", ctx=S1)
    memory.write("- likes tea\n- lives in Lugano\n", ctx=S1)
    assert memory.read() == "- likes tea\n- lives in Lugano\n"


async def test_of_two_writes_from_one_read_only_the_first_is_kept(
    memory: FileMemory, memory_path: Path
) -> None:
    saved(memory_path, "- likes tea\n")
    memory.read(ctx=S1)
    memory.read(ctx=S2)
    results = await asyncio.gather(
        asyncio.to_thread(memory.write, "- likes coffee\n", ctx=S1),
        asyncio.to_thread(memory.write, "- likes juice\n", ctx=S2),
        return_exceptions=True,
    )
    assert sum(isinstance(r, ToolError) for r in results) == 1
    assert memory_path.read_text(encoding="utf-8") in (
        "- likes coffee\n",
        "- likes juice\n",
    )


def test_an_empty_file_must_be_read_before_the_first_write(
    memory: FileMemory, memory_path: Path
) -> None:
    saved(memory_path, "")
    with pytest.raises(ToolError, match="changed since you last read it"):
        memory.write("- likes tea\n", ctx=S1)
    memory.read(ctx=S1)
    assert memory.write("- likes tea\n", ctx=S1) == "Memory saved."


def test_a_read_by_one_user_does_not_let_another_write(
    memory: FileMemory, memory_path: Path
) -> None:
    alice = InvocationContext(session_id="s", user_id="alice")
    bob = InvocationContext(session_id="s", user_id="bob")
    saved(memory_path, "- likes tea\n")
    memory.read(ctx=alice)
    with pytest.raises(ToolError, match="changed since you last read it"):
        memory.write("- likes coffee\n", ctx=bob)
    memory.write("- likes coffee\n", ctx=alice)


def _other_conversation_rewrites(memory: FileMemory, path: Path) -> str:
    memory.read(ctx=S2)
    memory.write("- likes tea\n- lives in Lugano\n", ctx=S2)
    return "- likes tea\n- lives in Lugano\n"


def _other_conversation_clears(memory: FileMemory, path: Path) -> str:
    memory.read(ctx=S2)
    memory.write("", ctx=S2)
    return ""


def _edited_by_hand(memory: FileMemory, path: Path) -> str:
    path.write_text("- edited by hand\n", encoding="utf-8")
    return "- edited by hand\n"


def _deleted(memory: FileMemory, path: Path) -> None:
    path.unlink()


def _read_long_ago(memory: FileMemory, path: Path) -> str:
    for i in range(256):
        memory.read(ctx=InvocationContext(session_id=f"other-{i}"))
    return "- likes tea\n"


@pytest.mark.parametrize(
    "change",
    [
        _other_conversation_rewrites,
        _other_conversation_clears,
        _edited_by_hand,
        _deleted,
        _read_long_ago,
    ],
    ids=[
        "rewritten-elsewhere",
        "cleared-elsewhere",
        "edited-by-hand",
        "deleted",
        "read-evicted",
    ],
)
def test_a_stale_write_is_refused_until_the_memory_is_read_again(
    memory: FileMemory, memory_path: Path, change
) -> None:
    saved(memory_path, "- likes tea\n")
    memory.read(ctx=S1)
    current = change(memory, memory_path)

    with pytest.raises(ToolError, match="changed since you last read it"):
        memory.write("- likes coffee\n", ctx=S1)
    assert (
        memory_path.read_text(encoding="utf-8") if memory_path.exists() else None
    ) == current

    memory.read(ctx=S1)
    assert memory.write("- likes coffee\n", ctx=S1) == "Memory saved."


def test_a_write_over_the_limit_is_refused(memory_path: Path) -> None:
    memory = FileMemory(path=memory_path, max_chars=10)
    with pytest.raises(ToolError, match="12 characters, over the limit of 10"):
        memory.write("- likes tea\n")
    assert not memory_path.exists()
    assert memory.write("- tea\n") == "Memory saved."


def test_no_limit(memory_path: Path) -> None:
    memory = FileMemory(path=memory_path, max_chars=None)
    memory.write("x" * 20_000)
    assert len(memory.read()) == 20_000


# --- files and errors --------------------------------------------------------


def test_a_failed_write_keeps_the_old_memory(
    memory: FileMemory, memory_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved(memory_path, "- likes tea\n")
    memory.read()

    def crash(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("ant_ai.core._files.os.replace", crash)
    with pytest.raises(ToolError, match="No space left on device"):
        memory.write("- likes coffee\n")
    assert memory_path.read_text(encoding="utf-8") == "- likes tea\n"
    assert [p.name for p in memory_path.parent.iterdir()] == ["MEMORY.md"]


def test_a_directory_at_the_path_raises(tmp_path: Path) -> None:
    memory = FileMemory(path=tmp_path)
    with pytest.raises(ToolError, match=str(tmp_path)):
        memory.read()
    with pytest.raises(ToolError, match=str(tmp_path)):
        memory.write("- likes tea\n")


def test_a_file_that_is_not_utf8_raises(memory: FileMemory, memory_path: Path) -> None:
    memory_path.parent.mkdir()
    memory_path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ToolError, match="not UTF-8"):
        memory.read()


def test_a_parent_that_is_a_file_raises(tmp_path: Path) -> None:
    (tmp_path / "state").write_text("", encoding="utf-8")
    memory = FileMemory(path=tmp_path / "state" / "MEMORY.md")
    with pytest.raises(ToolError, match="MEMORY.md"):
        memory.write("- likes tea\n")


# --- as seen by the model ----------------------------------------------------


def test_only_read_and_write_are_exposed_to_the_model(memory: FileMemory) -> None:
    registry = ToolRegistry([memory])
    assert {t["function"]["name"] for t in registry.to_serialized()} == {
        "FileMemory_read",
        "FileMemory_write",
    }
    assert registry["FileMemory_read"].parameters["properties"] == {}
    assert registry["FileMemory_write"].parameters["required"] == ["content"]
    assert registry["FileMemory_read"].wants_context
    assert registry["FileMemory_write"].wants_context


async def test_an_agent_with_it_as_memory_reads_and_writes_it(
    memory: FileMemory, memory_path: Path
) -> None:
    saved(memory_path, "- likes tea\n")
    llm = ScriptedLLM(
        call("FileMemory_read", call_id="c1"),
        call("FileMemory_write", {"content": "- likes tea\n- lives in Lugano\n"}, "c2"),
        "done",
    )
    agent = Agent(name="a", system_prompt="sys", llm=llm, memory=memory)

    await agent.ainvoke(State(messages=[Message(role="user", content="hi")]), ctx=S1)

    results = [m for m in llm.seen[-1] if isinstance(m, ToolCallResultMessage)]
    assert [r.content for r in results] == ["- likes tea\n", "Memory saved."]
    assert memory_path.read_text(encoding="utf-8") == "- likes tea\n- lives in Lugano\n"
