from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from ant_ai.core.types import InvocationContext
from ant_ai.tools.builtins._terminal import _MAX_UNREAD
from ant_ai.tools.builtins.shell_tool import ShellTool
from ant_ai.tools.tool import ToolError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs a Unix system")


@pytest.fixture
def shell(tmp_path: Path) -> Iterator[ShellTool]:
    tool = ShellTool(cwd=str(tmp_path), interactive=True)
    yield tool
    for sessions in tool._sessions.values():
        for terminal in sessions.values():
            terminal.kill()


def test_the_tools_are_added_on_request() -> None:
    def names(tool: ShellTool) -> list[str | None]:
        return [t.name for t in tool._expand_namespace()]

    assert names(ShellTool()) == ["ShellTool_run"]
    assert names(ShellTool(interactive=True)) == [
        "ShellTool_run", "ShellTool_start", "ShellTool_send", "ShellTool_stop",
    ]  # fmt: skip


def test_a_program_that_ends(shell: ShellTool, tmp_path: Path) -> None:
    result = shell.start("pwd; echo err >&2; exit 3")
    assert result["output"] == f"{tmp_path.resolve()}\nerr\n"
    assert (result["running"], result["returncode"]) == (False, 3)
    with pytest.raises(ToolError, match="No session"):
        shell.send(result["session"])


def test_the_last_output_is_read(shell: ShellTool) -> None:
    for _ in range(5):
        result = shell.start("sleep 0.05; echo done; printf '\\303'")
        assert (result["output"], result["returncode"]) == ("done\n\ufffd", 0)


def test_an_interpreter_keeps_its_state(shell: ShellTool) -> None:
    started = shell.start(f"{sys.executable} -i -u -c 'x = 20'")
    assert started["running"]
    assert ">>>" in started["output"]
    assert "42" in shell.send(started["session"], "print(x + 22)\n")["output"]
    assert shell.send(started["session"], "exit(5)\n")["returncode"] == 5


def test_ctrl_c_interrupts(shell: ShellTool) -> None:
    started = shell.start("trap 'echo caught; exit 7' INT; echo on; cat")
    result = shell.send(started["session"], "\u0003")
    assert "caught" in result["output"]
    assert result["returncode"] == 7


def test_a_silent_program_is_not_waited_for(shell: ShellTool) -> None:
    before = time.monotonic()
    assert shell.start("sleep 30", wait=0.5)["running"]
    leaves_its_terminal = "exec </dev/null >/dev/null 2>&1; sleep 30"
    assert shell.start(leaves_its_terminal, wait=0.5)["running"]
    assert time.monotonic() - before < 5


def test_the_latest_output_is_kept(shell: ShellTool) -> None:
    result = shell.start(f"yes | head -c {3 * _MAX_UNREAD}; echo; echo last")
    output = result["output"]
    while result["running"]:
        result = shell.send(result["session"])
        output += result["output"]
    assert "[earlier output dropped]" in output
    assert output.endswith("last\n")


def test_long_input_arrives(shell: ShellTool, tmp_path: Path) -> None:
    started = shell.start("cat > copy", wait=0.2)
    shell.send(started["session"], "0123456789\n" * 5000, wait=0)
    assert shell.send(started["session"], "\u0004")["returncode"] == 0
    assert (tmp_path / "copy").read_text() == "0123456789\n" * 5000


def test_stop_kills_the_program(shell: ShellTool, tmp_path: Path) -> None:
    started = shell.start("echo on; (sleep 1; touch late) & wait")
    shell.stop(started["session"])
    time.sleep(1.5)
    assert not (tmp_path / "late").exists()


def test_sessions_are_limited(shell: ShellTool) -> None:
    shell.max_sessions = 1
    shell.start("sleep 30", wait=0)
    with pytest.raises(ToolError, match="Too many sessions"):
        shell.start("sleep 30")


def test_conversations_have_their_own_sessions(shell: ShellTool) -> None:
    shell.max_sessions = 1
    alice = InvocationContext(session_id="alice")
    bob = InvocationContext(session_id="bob")
    session = shell.start("cat", wait=0, ctx=alice)["session"]
    with pytest.raises(ToolError, match="running: none"):
        shell.send(session, "hi\n", ctx=bob)
    with pytest.raises(ToolError, match="No session"):
        shell.stop(session, ctx=bob)
    assert shell.start("cat", wait=0, ctx=bob)["running"]
    assert shell.send(session, "hi\n", ctx=alice)["output"] == "hi\n"


def test_the_command_lists_are_followed(shell: ShellTool, tmp_path: Path) -> None:
    shell.allowed_commands = [r"cat\b"]
    shell.blocked_commands = ["DROP TABLE"]
    with pytest.raises(ToolError, match="not allowed"):
        shell.start("touch pwned")
    session = shell.start("cat", wait=0)["session"]
    with pytest.raises(ToolError, match="blocked"):
        shell.send(session, "DROP TABLE x\n")
    assert shell.send(session, "hi\n")["output"] == "hi\n"
    assert not (tmp_path / "pwned").exists()


def test_a_missing_directory_is_reported() -> None:
    with pytest.raises(ToolError, match="not found"):
        ShellTool(cwd="/nonexistent_path_xyz").start("pwd")
