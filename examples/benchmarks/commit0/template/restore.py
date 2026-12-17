"""Put the benchmark's tests back over the submitted source.

The submission replaces the whole source directory, which in some repositories
holds tests too. Its own tests and pytest settings are dropped.
"""

import subprocess
import sys
from pathlib import Path

source_dir, test_dir = map(Path, sys.argv[1:3])
SETTINGS = {"conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"}


def affects_tests(path: Path) -> bool:
    if path.name in SETTINGS or not {"test", "tests"}.isdisjoint(path.parts[:-1]):
        return True
    # Elsewhere a name like `lint_module_test.py` may be code to implement.
    return path.is_relative_to(test_dir) and (
        source_dir in test_dir.parents
        or path.name.startswith("test_")
        or path.name.endswith("_test.py")
    )


for path in [p for p in source_dir.rglob("*") if not p.is_dir() or p.is_symlink()]:
    if affects_tests(path) or path.is_symlink():
        path.unlink()
tracked = subprocess.run(
    ["git", "ls-files", "-z", "--", str(source_dir)],
    check=True,
    capture_output=True,
    text=True,
).stdout.split("\0")
kept = [name for name in tracked if name and affects_tests(Path(name))]
if kept:
    subprocess.run(
        ["git", "checkout", "HEAD", "--pathspec-from-file=-", "--pathspec-file-nul"],
        check=True,
        input="\0".join(kept),
        text=True,
    )
