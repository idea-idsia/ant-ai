"""The files of this machine that the tools in a sandbox need, and no others."""

from __future__ import annotations

import ast
import hashlib
import importlib.machinery
import importlib.util
import sysconfig
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath

from loguru import logger

import ant_ai
from ant_ai.sandbox.layout import PROJECT_DIR
from ant_ai.sandbox.project import files_under

_OUTSIDE = ".outside"
"""Where files from outside the project go, in `PROJECT_DIR`."""
_INSTALLED = ("site-packages", "dist-packages")
_STDLIB = tuple(
    Path(path).resolve()
    for kind in ("stdlib", "platstdlib")
    if (path := sysconfig.get_path(kind))
)
_ANT_AI = Path(next(iter(ant_ai.__path__))).resolve()


class Sources:
    """The modules that tools import, the folders of skills, and what was asked for.

    Files keep their place in `project`, so that a module finds those beside it.

    Args:
        project: Directory of the user's code.
        include: Files and directories to add, relative to `project`, for what
            tools read or import in ways that cannot be seen.
    """

    def __init__(self, project: Path, include: Sequence[str] = ()) -> None:
        self._project: Path = project.resolve()
        self._include: tuple[str, ...] = tuple(include)
        self.paths: list[str] = []
        """Directories to import from, relative to `PROJECT_DIR`."""
        self._files: dict[str, Path] = {}
        self._taken: int = 0
        self._modules: set[str] = set()
        self._included: bool = False

    def add_modules(self, modules: Mapping[str, Path | None]) -> None:
        """Add the modules, where they are from this machine's code, and all that
        they import of it; a module that is a script comes with its file.

        Raises:
            ValueError: An entry of `include` is not in the project.
        """
        self._add_included()
        todo = dict(modules)
        while todo:
            name, script = todo.popitem()
            if name in self._modules:
                continue
            self._modules.add(name)
            found = (script, False) if script else _source_of(name)
            if found is None:
                continue
            file, is_package = found
            self._add_module(name, file, is_package)
            parents = name.split(".")[:-1]
            todo |= {".".join(parents[: i + 1]): None for i in range(len(parents))}
            package = name if is_package else name.rpartition(".")[0]
            todo |= dict.fromkeys(_imports(file, package))

    def add_folder(self, folder: Path) -> PurePosixPath:
        """Add the files in `folder`, such as a skill, and return its place in the
        sandbox."""
        folder = folder.resolve()
        target = self._target(folder)
        for file in files_under(folder):
            self._files.setdefault(f"{target}/{file.as_posix()}", folder / file)
        return PurePosixPath(PROJECT_DIR) / target

    def take(self) -> dict[str, Path]:
        """The files added since the last call, by their path in `PROJECT_DIR`."""
        new = dict(list(self._files.items())[self._taken :])
        self._taken = len(self._files)
        return new

    def give_back(self) -> None:
        """Have `take` return every file again, as copying them failed."""
        self._taken = 0

    def _add_module(self, name: str, file: Path, is_package: bool) -> None:
        path = name.replace(".", "/") + ("/__init__.py" if is_package else ".py")
        root = file.parents[path.count("/")]
        # Some packages are installed or linked under another name than their own.
        as_named = file == root / path
        place = self._target(root) if as_named else f"{_OUTSIDE}/renamed"
        if place not in self.paths:
            self.paths.append(place)
        self._files.setdefault(str(PurePosixPath(place, path)), file)

    def _target(self, directory: Path) -> str:
        if directory.is_relative_to(self._project):
            return directory.relative_to(self._project).as_posix()
        digest = hashlib.sha256(str(directory).encode()).hexdigest()[:8]
        return f"{_OUTSIDE}/{digest}/{directory.name}"

    def _add_included(self) -> None:
        if self._included:
            return
        for entry in self._include:
            path = (self._project / entry).resolve()
            if not path.is_relative_to(self._project) or not path.exists():
                raise ValueError(f"`include`: {entry} is not in {self._project}")
            relative = path.relative_to(self._project)
            files = [Path()] if path.is_file() else files_under(path)
            for file in files:
                self._files.setdefault((relative / file).as_posix(), path / file)
            logger.info("sandbox: including {} ({} files)", entry, len(files))
        if self._include:
            places = ("src", ".") if (self._project / "src").is_dir() else (".",)
            self.paths += [place for place in places if place not in self.paths]
        self._included = True


def _source_of(name: str) -> tuple[Path, bool] | None:
    """The file of the module `name`, and whether it is a package; None if it is
    not from the user's own code or there is none."""
    top, *rest = name.split(".")
    try:
        spec = importlib.util.find_spec(top)
    except ImportError, ValueError:
        return None
    # Found step by step: `find_spec` of a submodule would import its package.
    for i in range(len(rest)):
        if spec is None or spec.submodule_search_locations is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(
            ".".join([top, *rest[: i + 1]]), list(spec.submodule_search_locations)
        )
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None
    file = Path(spec.origin).resolve()
    if not _is_own(file):
        return None
    return file, spec.submodule_search_locations is not None


def _is_own(file: Path) -> bool:
    return (
        not any(part in _INSTALLED for part in file.parts)
        and not any(file.is_relative_to(directory) for directory in _STDLIB)
        and not file.is_relative_to(_ANT_AI)
    )


def _imports(file: Path, package: str) -> Iterator[str]:
    """The modules that `file` may import, some of which are other names instead."""
    try:
        tree = ast.parse(file.read_bytes())
    except SyntaxError, ValueError:
        return
    for node in _running(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                try:
                    module = importlib.util.resolve_name(
                        "." * node.level + module, package
                    )
                except ImportError:
                    continue
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)


def _running(node: ast.AST) -> Iterator[ast.AST]:
    """The nodes under `node`, but not what is only for type checkers."""
    children: Iterable[ast.AST] = ast.iter_child_nodes(node)
    if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
        children = node.orelse
    for child in children:
        yield child
        yield from _running(child)
