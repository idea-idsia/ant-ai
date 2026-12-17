"""Finds the user's project, and the files in a directory that may enter a sandbox."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path

from loguru import logger

from ant_ai.sandbox.protocol import SandboxError

_SKIPPED_DIRS: frozenset[str] = frozenset(
    {
        ".aws", ".azure", ".docker", ".git", ".gnupg", ".hg", ".kube", ".mypy_cache",
        ".nox", ".pytest_cache", ".ruff_cache", ".ssh", ".svn", ".tox", ".venv",
        "__pycache__", "node_modules", "venv",
    }
)  # fmt: skip
_SKIPPED_PARTS: frozenset[str] = _SKIPPED_DIRS | {"site-packages"}
_SECRETS: tuple[str, ...] = (
    ".env*", "*.env", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore",
    "*.kdbx", "*.ppk", "*.gpg", "*.asc", "*.ovpn",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    ".netrc", "_netrc", ".pypirc", ".npmrc", ".pgpass", ".htpasswd", ".git-credentials",
)  # fmt: skip
_SECRET_DATA: tuple[str, ...] = (
    "*credential*", "*secret*", "*service*account*", "*token*", "*password*", "*apikey*",
    "*api_key*", "*api-key*", "client_secret*",
)  # fmt: skip
_NOT_SECRET: tuple[str, ...] = ("tokenizer*",)
_SECRET_DIRS: frozenset[str] = frozenset(
    {
        "credential", "credentials", "password", "passwords", "secret", "secrets",
        ".credentials", ".secrets", "tokens",
    }
)  # fmt: skip
_DATA_SUFFIXES: frozenset[str] = frozenset(
    {"", ".cfg", ".conf", ".csv", ".ini", ".json", ".toml", ".txt", ".yaml", ".yml"}
)


def find_project_root(start: Path) -> Path | None:
    """`start`, or the nearest directory above it, with a `pyproject.toml`."""
    return next(
        (d for d in (start, *start.parents) if (d / "pyproject.toml").is_file()), None
    )


def files_under(directory: Path) -> list[Path]:
    """The files in `directory`, relative to it, without secrets, caches and
    environments.

    In a git repository, ignored files are left out too, unless `directory` itself
    is ignored. The likely secrets left out are logged.

    Raises:
        SandboxError: Git could not list the files of a repository.
    """
    listed = list(_source_files(directory)) or list(_walk_files(directory))
    files = [p for p in listed if not _is_skipped(p) and _stays_in(directory, p)]
    secrets = {p for p in files if _looks_secret(directory, p)}
    if secrets:
        logger.warning(
            "sandbox: not copied, as their names look like secrets: {}",
            ", ".join(sorted(p.as_posix() for p in secrets)),
        )
    return [p for p in files if p not in secrets]


def _stays_in(directory: Path, relative: Path) -> bool:
    """Whether a path is a file of `directory`, and no link out of it."""
    path = (directory / relative).resolve()
    return path.is_file() and path.is_relative_to(directory.resolve())


def _is_skipped(relative: Path) -> bool:
    """Whether a path is in a cache, an environment or the like."""
    return not _SKIPPED_PARTS.isdisjoint(relative.parts)


def _looks_secret(project: Path, relative: Path) -> bool:
    if any(_matches(part, _SECRETS) for part in relative.parts):
        return True
    # Directories only count by their exact name: a package may be `tokenizer`.
    in_secret_dir = any(p.lower() in _SECRET_DIRS for p in relative.parts[:-1])
    return not (project / relative).is_dir() and (
        _is_secret(relative.name) or (in_secret_dir and _is_data(relative.name))
    )


def _source_files(directory: Path) -> Iterator[Path]:
    listed: list[Path] | None = _git_files(directory)
    if listed is None:
        yield from _walk_files(directory)
        return
    for relative in listed:
        path: Path = directory / relative
        if path.is_symlink() or not path.is_dir():
            yield relative
        # A submodule or nested repository; one not checked out has no `.git`.
        elif (path / ".git").exists():
            for nested in _source_files(path):
                yield relative / nested


def _git_files(project: Path) -> list[Path] | None:
    """The files git tracks or would add; None without git or a repository."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=project,
            capture_output=True,
            env={**os.environ, "LC_ALL": "C"},
        )
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SandboxError(f"Cannot run git: {exc}") from exc
    if listed.returncode != 0:
        error: str = listed.stderr.decode(errors="replace").strip()
        # A repository with a broken link to its data gets another message.
        if "not a git repository (or any" in error:
            return None
        raise SandboxError(
            f"Git cannot tell which files of {project} are ignored: {error}"
        )
    return [Path(name) for name in os.fsdecode(listed.stdout).split("\0") if name]


def _walk_files(project: Path) -> Iterator[Path]:
    for directory, names, files in os.walk(project):
        here = Path(directory)
        links: list[str] = [n for n in names if (here / n).is_symlink()]
        names[:] = [
            n
            for n in names
            if n not in _SKIPPED_DIRS and not (here / n / "pyvenv.cfg").exists()
        ]
        for name in [*files, *links]:
            yield (here / name).relative_to(project)


def _is_secret(name: str) -> bool:
    return _matches(name, _SECRETS) or (
        _is_data(name)
        and _matches(name, _SECRET_DATA)
        and not _matches(name, _NOT_SECRET)
    )


def _is_data(name: str) -> bool:
    return Path(name.lower()).suffix in _DATA_SUFFIXES


def _matches(name: str, patterns: tuple[str, ...]) -> bool:
    lowered: str = name.lower()
    return any(fnmatch(lowered, pattern) for pattern in patterns)
