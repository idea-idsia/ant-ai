from __future__ import annotations

import pytest
from dotenv import load_dotenv

load_dotenv()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        # One worker owns the docker-compose Postgres, so no worker tears it down
        # while another is still using it.
        if item.get_closest_marker("postgres"):
            item.add_marker(pytest.mark.xdist_group("postgres"))
