from __future__ import annotations

from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()

_TESTS = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        # The layer is the top-level directory: tests/unit or tests/integration.
        layer = item.path.relative_to(_TESTS).parts[0]
        item.add_marker(getattr(pytest.mark, layer))
        # One worker owns the docker-compose Postgres, so no worker tears it down
        # while another is still using it.
        if item.get_closest_marker("postgres"):
            item.add_marker(pytest.mark.xdist_group("postgres"))
