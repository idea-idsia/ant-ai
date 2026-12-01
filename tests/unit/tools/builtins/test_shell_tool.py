from __future__ import annotations

from pathlib import Path

import pytest

from ant_ai.tools.builtins.shell_tool import ShellTool

# Every refused command would create `pwned` in the workspace if it ran, so a
# policy regression shows up as a stray file instead of touching the host.
SENTINEL = "pwned"


def test_run_returns_stdout_stderr_and_returncode(tmp_path: Path) -> None:
    result = ShellTool(cwd=str(tmp_path)).run("echo out; echo err >&2; exit 3")
    assert result == {"stdout": "out\n", "stderr": "err\n", "returncode": 3}


def test_run_runs_in_the_workspace(tmp_path: Path) -> None:
    ShellTool(cwd=str(tmp_path)).run("touch made-here")
    assert (tmp_path / "made-here").exists()


def test_run_timeout_returns_error(tmp_path: Path) -> None:
    result = ShellTool(cwd=str(tmp_path), timeout=1).run("sleep 10")
    assert result["returncode"] == -1
    assert "timed out" in result["stderr"]


def test_run_invalid_cwd_returns_error() -> None:
    result = ShellTool(cwd="/nonexistent_path_xyz").run("echo hi")
    assert result["returncode"] == -1
    assert "not found" in result["stderr"]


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
def test_policy_refuses_command(
    tmp_path: Path,
    allowed: list[str] | None,
    blocked: list[str] | None,
    command: str,
    reason: str,
) -> None:
    tool = ShellTool(
        cwd=str(tmp_path), allowed_commands=allowed, blocked_commands=blocked
    )
    result = tool.run(command)
    assert result["returncode"] == -1
    assert reason in result["stderr"].lower()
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
def test_policy_runs_permitted_command(
    tmp_path: Path, allowed: list[str] | None, blocked: list[str] | None, command: str
) -> None:
    tool = ShellTool(
        cwd=str(tmp_path), allowed_commands=allowed, blocked_commands=blocked
    )
    assert tool.run(command) == {"stdout": "hi\n", "stderr": "", "returncode": 0}
