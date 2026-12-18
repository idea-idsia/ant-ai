from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from ant_ai.tools.builtins.shell_tool import ShellTool
from ant_ai.tools.tool import ToolError

# Every refused command would create `pwned` in the workspace if it ran, so a
# policy regression shows up as a stray file instead of touching the host.
SENTINEL = "pwned"


def result(stdout: str = "", stderr: str = "", returncode: int | None = 0) -> dict:
    return {
        "stdout": stdout,
        "stderr": stderr,
        "returncode": returncode,
        "timed_out": False,
    }


async def test_run_returns_stdout_stderr_and_returncode(tmp_path: Path) -> None:
    got = await ShellTool(cwd=str(tmp_path)).run("echo out; echo err >&2; exit 3")
    assert got == result("out\n", "err\n", 3)


async def test_run_runs_in_the_workspace(tmp_path: Path) -> None:
    await ShellTool(cwd=str(tmp_path)).run("touch made-here")
    assert (tmp_path / "made-here").exists()


async def test_run_timeout_keeps_the_output(tmp_path: Path) -> None:
    command = "echo out; echo err >&2; exec sleep 10"
    got = await ShellTool(cwd=str(tmp_path), timeout=1).run(command)
    assert got == {**result("out\n", "err\n", None), "timed_out": True}


async def test_run_timeout_kills_the_whole_command(tmp_path: Path) -> None:
    shell = ShellTool(cwd=str(tmp_path), timeout=1)
    assert (await shell.run("(sleep 2; touch late) && true"))["timed_out"]
    await asyncio.sleep(1.5)
    assert not (tmp_path / "late").exists()


async def test_background_programs_do_not_hold_the_call(tmp_path: Path) -> None:
    shell = ShellTool(cwd=str(tmp_path), timeout=30)
    started = time.monotonic()
    got = await shell.run("(sleep 1; touch later) & echo started")
    assert got == result("started\n")
    assert time.monotonic() - started < 1
    await asyncio.sleep(1.5)
    assert (tmp_path / "later").exists()


async def test_the_model_gets_the_start_and_end_of_a_long_output(
    tmp_path: Path,
) -> None:
    shell = ShellTool(cwd=str(tmp_path), max_output_chars=10)
    got = await shell.run("printf 'abcde%.0s' $(seq 100); printf END; echo oops >&2")
    assert len(got["stdout"]) == 503

    shown = shell.process_output(got, "run", {"command": "..."})

    assert shown["stdout"] == (
        "abcde\n[… 493 characters left out: filter the output, e.g. with `grep`, "
        "`head` or `tail` …]\ndeEND"
    )
    assert shown["stderr"] == "oops\n"
    assert shown["returncode"] == 0


async def test_an_output_past_the_memory_guard_keeps_its_start_and_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ant_ai.tools.builtins.shell_tool._CAPTURE_BYTES", 10)
    shell = ShellTool(cwd=str(tmp_path), max_output_chars=None)
    got = await shell.run("printf 'abcde%.0s' $(seq 100); printf END")
    assert got["stdout"] == "abcde\n[… 493 bytes left out …]\ndeEND"


async def test_cancelling_the_call_stops_the_command(tmp_path: Path) -> None:
    [run] = ShellTool(cwd=str(tmp_path))._expand_namespace()
    call = asyncio.create_task(run.ainvoke("touch on; (sleep 2; touch late) && true"))
    while not (tmp_path / "on").exists():
        await asyncio.sleep(0.02)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await asyncio.sleep(2.5)
    assert not (tmp_path / "late").exists()


async def test_run_invalid_cwd_raises() -> None:
    with pytest.raises(ToolError, match="not found"):
        await ShellTool(cwd="/nonexistent_path_xyz").run("echo hi")


@pytest.mark.parametrize(
    "allowed,blocked,command,reason",
    [
        pytest.param(None, [r"\btouch\b"], "touch pwned", "blocked", id="blocked"),
        pytest.param(
            None, [r">\s*pwned"], "echo x > pwned", "blocked", id="blocked-regex"
        ),
        pytest.param(
            ["touch"], [r"\btouch\b"], "touch pwned", "blocked", id="block-beats-allow"
        ),
        pytest.param(["echo"], None, "touch pwned", "not allowed", id="not-allowed"),
        pytest.param(
            ["echo"], None, "touch pwned echo", "not allowed", id="allow-anchored"
        ),
        *(
            pytest.param([r"^echo\b"], None, cmd, "not allowed", id=f"chain-{i}")
            for i, cmd in enumerate(
                [
                    "echo hi; touch pwned",
                    "echo hi && touch pwned",
                    "echo hi || touch pwned",
                    "echo hi | touch pwned",
                    "echo hi |& touch pwned",
                    "echo hi & touch pwned",
                    "echo hi\ntouch pwned",
                    "echo $(touch pwned)",
                    "echo `touch pwned`",
                    "echo <(touch pwned)",
                ]
            )
        ),
    ],
)
async def test_policy_refuses_command(
    tmp_path: Path,
    allowed: list[str] | None,
    blocked: list[str] | None,
    command: str,
    reason: str,
) -> None:
    tool = ShellTool(
        cwd=str(tmp_path), allowed_commands=allowed, blocked_commands=blocked
    )
    with pytest.raises(ToolError, match=f"(?i){reason}"):
        await tool.run(command)
    assert not (tmp_path / SENTINEL).exists()


@pytest.mark.parametrize(
    "allowed,blocked,command",
    [
        pytest.param(None, None, "echo hi", id="no-policy"),
        pytest.param(None, [r"\bsudo\b"], "echo hi", id="blocklist-miss"),
        pytest.param(["echo"], None, "echo hi", id="allowlist-hit"),
        pytest.param([r"^echo\b", r"^grep\b"], None, "echo hi | grep hi", id="pipe"),
        pytest.param([r"^echo\b"], None, "echo hi 2>&1", id="redirect"),
    ],
)
async def test_policy_runs_permitted_command(
    tmp_path: Path, allowed: list[str] | None, blocked: list[str] | None, command: str
) -> None:
    tool = ShellTool(
        cwd=str(tmp_path), allowed_commands=allowed, blocked_commands=blocked
    )
    assert await tool.run(command) == result("hi\n")
