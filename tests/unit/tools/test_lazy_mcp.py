from __future__ import annotations

import subprocess
import sys

import pytest

import ant_ai.tools


@pytest.mark.parametrize(
    ("code", "imported"),
    [
        ("import ant_ai", False),
        ("import ant_ai.acp", False),
        ("from ant_ai.tools import mcp_tools_from_url", True),
        ("from ant_ai.tools import MCPStdioServer", True),
    ],
)
def test_mcp_is_imported_only_when_it_is_used(code, imported):
    result = subprocess.run(
        [sys.executable, "-c", f"{code}\nimport sys\nprint('mcp' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == str(imported)


def test_the_tools_package_lists_and_resolves_its_public_names():
    assert set(ant_ai.tools.__all__) <= set(dir(ant_ai.tools))
    assert all(hasattr(ant_ai.tools, name) for name in ant_ai.tools.__all__)
    assert not hasattr(ant_ai.tools, "no_such_name")
