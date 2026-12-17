"""Sends tools to the worker in the sandbox, each with exactly what it uses.

What can be imported goes by name; a function defined in another one goes as its
code and the values it uses. Something live, such as a connection or a lock, stays
behind: the tool is refused, and the error names it. Only the host packs and only
the worker unpacks, so nothing from the sandbox is ever unpickled.
"""

from __future__ import annotations

import copyreg
import importlib
import io
import marshal
import pickle
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, is_dataclass
from operator import attrgetter
from pathlib import Path
from types import CellType, CodeType, FunctionType, MethodType, ModuleType
from typing import Any

from pydantic import BaseModel, SecretBytes, SecretStr

from ant_ai.environment.local import LocalEnvironment, default_workspace
from ant_ai.llm.protocol import ChatLLM
from ant_ai.sandbox.imports import MAIN, running_script
from ant_ai.tools.tool import Tool

# Set again by the worker, from the function.
_DERIVED = {"_source": None, "_func_signature": None}

# The globals of functions defined in a notebook or a shell, which no module has.
_notebook: dict[str, Any] = {"__name__": "notebook", "__builtins__": __builtins__}


class NotShippableError(ValueError):
    """A tool needs something that cannot leave this process."""


@dataclass(frozen=True)
class Shipment:
    """Tools, packed together so that they keep sharing what they share here."""

    data: bytes
    modules: dict[str, Path | None]
    """The modules it imports, with the file of a script being run."""
    main: str | None
    """The name the sandbox imports the script being run by."""
    values: dict[str, list[str]]
    """The names of the values sent along with each function."""


def ship(tools: Mapping[str, Tool]) -> Shipment:
    """Pack `tools`, by the key the worker finds each by.

    Raises:
        NotShippableError: One of them uses something live, or a class that the
            sandbox cannot import.
    """
    try:
        return _ship(dict(tools))
    except Exception:
        problems = [why for tool in tools.values() if (why := _problem(tool))]
        if not problems:
            raise
        raise NotShippableError("; ".join(problems)) from None


def unship(data: bytes, main: str | None) -> dict[str, Tool]:
    """The tools of a `Shipment`, in the worker."""
    return _Unpickler(io.BytesIO(data), main).load()


def _ship(content: Any) -> Shipment:
    file = io.BytesIO()
    pickler = _Pickler(file)
    pickler.dump(content)
    script = running_script()
    main = script[0] if script and script[0] in pickler.modules else None
    return Shipment(
        data=file.getvalue(),
        modules={
            name: script[1] if script and name == main else None
            for name in sorted(pickler.modules)
        },
        main=main,
        values=pickler.values,
    )


def _problem(tool: Tool) -> str | None:
    """Why `tool` cannot be sent, or None if it can."""
    try:
        _ship(tool)
    except Exception as exc:
        where, reason = _culprit(tool, exc, set())
        return f"{tool.name} uses {f'`{where}`, ' if where else ''}{reason}"
    return None


def _culprit(value: Any, error: Exception, seen: set[int]) -> tuple[str, str]:
    """The name of what keeps `value` from being sent, and what is wrong with it."""
    seen.add(id(value))
    for name, part in _parts(value):
        if id(part) in seen:
            continue
        try:
            _ship(part)
        except Exception as exc:
            where, reason = _culprit(part, exc, seen)
            # An item of a collection goes by the name of the collection.
            return name + where if where.startswith("[") else where or name, reason
    if isinstance(error, NotShippableError):
        return "", str(error)
    return "", f"a live {type(value).__name__} ({error})"


def _parts(value: Any) -> Iterator[tuple[str, Any]]:
    """What `value` refers to, by the name its author knows it by."""
    if isinstance(value, MethodType):
        value = value.__self__
    if isinstance(value, FunctionType):
        for name, cell in _cells(value).items():
            if cell:
                yield name, cell[0]
        yield from zip(_defaulted(value), value.__defaults__ or (), strict=False)
        yield from (value.__kwdefaults__ or {}).items()
        if _home(value) is None:
            yield from _used_globals(value).items()
    elif isinstance(value, Tool):
        if value._func is not None:
            yield from _parts(value._func)
        yield from value.__dict__.items()
        yield from (value.__pydantic_private__ or {}).items()
    elif isinstance(value, dict):
        yield from ((f"[{key!r}]", part) for key, part in value.items())
    elif isinstance(value, (list, tuple, set, frozenset)):
        yield from ((f"[{i}]", part) for i, part in enumerate(value))
    elif is_dataclass(value) or isinstance(value, BaseModel):
        yield from getattr(value, "__dict__", {}).items()


class _Pickler(pickle.Pickler):
    def __init__(self, file: io.BytesIO) -> None:
        super().__init__(file, protocol=5)
        self.modules: set[str] = set()
        self.values: dict[str, list[str]] = {}

    def reducer_override(self, obj: Any) -> Any:
        if isinstance(obj, type):
            return self._class(obj)
        if isinstance(obj, FunctionType):
            return self._function(obj)
        if isinstance(obj, ModuleType):
            return importlib.import_module, (self._named(obj.__name__),)
        if isinstance(obj, Tool):
            return _reduce_tool(obj)
        if isinstance(obj, (SecretStr, SecretBytes)):
            raise NotShippableError("a secret")
        if ChatLLM in type(obj).__mro__:
            raise NotShippableError(f"a model ({type(obj).__name__}), with its key")
        if type(obj) is LocalEnvironment:
            # This machine, wherever it is: the sandbox's workspace there.
            here = obj.workdir == LocalEnvironment(default_workspace()).workdir
            return LocalEnvironment, () if here else (obj.workdir,)
        if not _is_data(obj):
            raise NotShippableError(f"a live {type(obj).__name__}")
        return NotImplemented

    def _class(self, cls: type) -> Any:
        if "<locals>" in cls.__qualname__:
            raise NotShippableError(
                f"the class {cls.__name__}, which is defined inside a function"
            )
        if cls.__module__ in MAIN and running_script() is None:
            raise NotShippableError(
                f"the class {cls.__name__}, which is defined in a notebook or a "
                "shell: put it in a module"
            )
        self._named(cls.__module__)
        return NotImplemented

    def _function(self, function: FunctionType) -> Any:
        home = _home(function)
        if home is not None:
            self._named(home)
            found = _find(sys.modules[home], function.__qualname__)
            if found is function:
                return NotImplemented
            if isinstance(found, Tool) and found._func is function:
                return _decorated, (self._named(home), function.__qualname__)
        cells = _cells(function)
        used = {} if home is not None else _used_globals(function)
        sent = {**{name: cell[0] for name, cell in cells.items() if cell}, **used}
        if names := [n for n, v in sent.items() if not _is_code(v)]:
            self.values.setdefault(function.__name__, names)
        new = (
            marshal.dumps(function.__code__),
            None if home is None else self._named(home),
            function.__name__,
        )
        state = {
            "cells": list(cells.values()),
            "globals": used,
            "attributes": {
                "__defaults__": function.__defaults__,
                "__kwdefaults__": function.__kwdefaults__,
                "__qualname__": function.__qualname__,
                "__doc__": function.__doc__,
            },
            "dict": vars(function),
        }
        # Filled once it exists, as it may refer to itself.
        return _new_function, new, state, None, None, _fill_function

    def _named(self, module: str) -> str:
        """The name the sandbox imports `module` by."""
        if module in MAIN and (script := running_script()):
            module = script[0]
        self.modules.add(module)
        return module


class _Unpickler(pickle.Unpickler):
    def __init__(self, file: io.BytesIO, main: str | None) -> None:
        super().__init__(file)
        self._main: str | None = main

    def find_class(self, module_name: str, global_name: str, /) -> Any:
        if module_name in MAIN and self._main is not None:
            module_name = self._main
        return super().find_class(module_name, global_name)


def _home(function: FunctionType) -> str | None:
    """The module whose globals `function` uses, if the sandbox can import it."""
    name = function.__module__
    module = sys.modules.get(name or "")
    if module is None or function.__globals__ is not vars(module):
        return None
    return None if name in MAIN and running_script() is None else name


def _find(module: ModuleType, qualname: str) -> Any:
    try:
        return attrgetter(qualname)(module)
    except AttributeError:
        return None


def _cells(function: FunctionType) -> dict[str, tuple[Any, ...]]:
    """The variables `function` takes from around it; `()` for one not assigned yet."""
    cells: dict[str, tuple[Any, ...]] = {}
    names = function.__code__.co_freevars
    for name, cell in zip(names, function.__closure__ or (), strict=True):
        try:
            cells[name] = (cell.cell_contents,)
        except ValueError:
            cells[name] = ()
    return cells


def _defaulted(function: FunctionType) -> tuple[str, ...]:
    """The names of the parameters with a value in `__defaults__`."""
    code, count = function.__code__, len(function.__defaults__ or ())
    return code.co_varnames[code.co_argcount - count : code.co_argcount]


def _used_globals(function: FunctionType) -> dict[str, Any]:
    names = _names(function.__code__)
    return {n: function.__globals__[n] for n in names if n in function.__globals__}


def _names(code: CodeType) -> list[str]:
    nested = [c for c in code.co_consts if isinstance(c, CodeType)]
    return [*code.co_names, *(name for c in nested for name in _names(c))]


def _is_code(value: Any) -> bool:
    return isinstance(value, (type, FunctionType, ModuleType, Tool)) or (
        callable(value) and not hasattr(value, "__dict__")
    )


def _is_data(obj: Any) -> bool:
    """Whether the state of `obj` says all about it.

    An instance of an ordinary class may stand for something outside, such as a
    container it knows the name of: its copy would not work, or worse.
    """
    cls = type(obj)
    if isinstance(
        obj, (BaseModel, BaseException, tuple, list, dict, set, frozenset, str, bytes)
    ):
        return True
    return (
        is_dataclass(obj)
        or cls in copyreg.dispatch_table
        or cls.__reduce_ex__ is not object.__reduce_ex__
        or cls.__reduce__ is not object.__reduce__
        or cls.__getstate__ is not object.__getstate__
    )


def _reduce_tool(tool: Tool) -> Any:
    """A copy of `tool` as it is, or, if it holds something live that its class
    makes, such as a lock, one made anew from its fields."""
    private = {**(tool.__pydantic_private__ or {}), **_DERIVED}
    live = [n for n, v in private.items() if n != "_func" and not _can_ship(v)]
    cls = type(tool)
    if live:
        made = set(live) <= _made_by_class(cls)
        if not made or cls.__init__ is not Tool.__init__:
            raise NotShippableError(f"`{live[0]}`, a live {_kind(private[live[0]])}")
        fields = {name: getattr(tool, name) for name in tool.model_fields_set}
        return _rebuilt_tool, (cls, fields)
    state = {
        "__dict__": dict(vars(tool)),
        "__pydantic_extra__": None,
        "__pydantic_fields_set__": set(tool.model_fields_set),
        "__pydantic_private__": private,
    }
    return _copied_tool, (cls, state)


def _made_by_class(cls: type[Tool]) -> set[str]:
    """The private attributes that a new instance of `cls` gets by itself."""
    attributes = cls.__private_attributes__
    if any(map(_sets_up, cls.__mro__)):
        return set(attributes)
    return {name for name, attr in attributes.items() if attr.default_factory}


def _sets_up(cls: type) -> bool:
    """Whether `cls` has a `model_post_init` of its own, not the one Pydantic adds."""
    method = vars(cls).get("model_post_init")
    return getattr(method, "__module__", "pydantic").partition(".")[0] != "pydantic"


def _can_ship(value: Any) -> bool:
    try:
        _ship(value)
    except Exception:
        return False
    return True


def _kind(value: Any) -> str:
    return type(value).__name__


def _copied_tool(cls: type[Tool], state: dict[str, Any]) -> Tool:
    tool = cls.__new__(cls)
    tool.__setstate__(state)
    return tool


def _rebuilt_tool(cls: type[Tool], fields: dict[str, Any]) -> Tool:
    return cls.model_validate(fields, by_alias=False, by_name=True)


def _decorated(module: str, qualname: str) -> Callable[..., Any] | None:
    """The function that `@tool` made a tool of, under its name."""
    return attrgetter(qualname)(importlib.import_module(module))._func


def _new_function(code: bytes, module: str | None, name: str) -> FunctionType:
    loaded: CodeType = marshal.loads(code)
    scope = _notebook if module is None else vars(importlib.import_module(module))
    cells = tuple(CellType() for _ in loaded.co_freevars)
    return FunctionType(loaded, scope, name, None, cells)


def _fill_function(function: FunctionType, state: dict[str, Any]) -> None:
    _notebook.update(state["globals"])
    for cell, content in zip(function.__closure__ or (), state["cells"], strict=True):
        if content:
            cell.cell_contents = content[0]
    for name, value in state["attributes"].items():
        setattr(function, name, value)
    vars(function).update(state["dict"])
