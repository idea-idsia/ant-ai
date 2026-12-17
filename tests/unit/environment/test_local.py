import sys
import time

import pytest

from ant_ai.environment import LocalEnvironment

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")


async def test_a_background_program_does_not_hold_the_command():
    start = time.monotonic()
    result = await LocalEnvironment().exec("sleep 5 & echo hi", timeout=20)

    assert (result.out, result.returncode, result.timed_out) == ("hi\n", 0, False)
    assert time.monotonic() - start < 3


async def test_endless_output_is_cut_until_the_timeout():
    result = await LocalEnvironment().exec("yes", timeout=1, max_output=10)

    assert (result.timed_out, result.out) == (True, "y\ny\ny\ny\ny\n")
    assert result.stdout_omitted > 0


async def test_the_timeout_covers_input_that_is_not_read():
    start = time.monotonic()
    result = await LocalEnvironment().exec(
        "sleep 4", stdin=b"x" * 3_000_000, timeout=0.5
    )

    assert result.timed_out
    assert time.monotonic() - start < 3
