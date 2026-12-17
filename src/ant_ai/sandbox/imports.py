"""Finds the objects the host and the sandbox both import, by their path."""

from __future__ import annotations

import importlib
import sys
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

MAIN = ("__main__", "__mp_main__")
"""Names of the script being run; `multiprocessing` adds the second."""


def running_script() -> tuple[str, Path] | None:
    """The name and file to import the script being run by; None in a notebook."""
    main = sys.modules["__main__"]
    file = getattr(main, "__file__", None)
    if file is None or not Path(file).is_file():
        return None
    spec = getattr(main, "__spec__", None)
    return (spec.name if spec else Path(file).stem), Path(file).resolve()


def import_object(path: str) -> Any:
    """Import the object at `path`, written `module:qualname`.

    Raises:
        ValueError: `path` is not of that form.
        ImportError: There is no such module or object.
    """
    module_name, _, qualname = path.partition(":")
    if not module_name or not qualname:
        raise ValueError(f"'{path}' is not an import path: write 'module:name'")
    module = importlib.import_module(module_name)
    try:
        return attrgetter(qualname)(module)
    except AttributeError as exc:
        raise ImportError(f"'{module_name}' has no '{qualname}'") from exc


def import_from(project: Path, path: str) -> Any:
    """Import the object at `path`, with `project` importable as in the sandbox."""
    for directory in (project / "src", project):
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    return import_object(path)


def import_function(project: Path, path: str) -> Callable[..., Any]:
    """Import the function at `path`, with `project` importable.

    Raises:
        TypeError: `path` is not that of a function.
    """
    function = import_from(project, path)
    if not callable(function):
        raise TypeError(f"'{path}' is a {type(function).__name__}, not a function")
    return function


def object_path(cls: type) -> str:
    """The import path of `cls`, for the other side to import it by.

    Raises:
        ValueError: `cls` cannot be imported by a path, for instance because it
            is defined in a function or in a notebook.
    """
    path = f"{cls.__module__}:{cls.__qualname__}"
    notebook = cls.__module__ in MAIN and running_script() is None
    if not notebook and "<locals>" not in cls.__qualname__:
        try:
            if import_object(path) is cls:
                return path
        except ImportError:
            pass
    raise ValueError(
        f"The sandbox cannot import '{path}': define it at the top level of a "
        "module of your project"
    )
