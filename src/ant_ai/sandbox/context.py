"""Passes an `InvocationContext` from the host to the sandbox."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from ant_ai.core.types import InvocationContext
from ant_ai.sandbox.imports import MAIN, import_object, object_path, running_script
from ant_ai.sandbox.messages import ContextData

if TYPE_CHECKING:
    from pathlib import Path


def encode_context(ctx: InvocationContext) -> ContextData:
    """Fields excluded from serialization stay on the host.

    Raises:
        ValueError: The sandbox would not get the same context.
    """
    cls = type(ctx)
    data = ContextData(
        cls=object_path(cls), fields=ctx.model_dump(mode="json", by_alias=False)
    )
    try:
        received = decode_context(data).model_dump(by_alias=False)
    except ValidationError as exc:
        changed = {str(error["loc"][0]) for error in exc.errors() if error["loc"]}
    else:
        sent = ctx.model_dump(by_alias=False)
        changed = {name for name in sent if not _same(sent[name], received.get(name))}
        if not changed:
            module = context_module(ctx)[0]
            return data.model_copy(update={"cls": f"{module}:{cls.__qualname__}"})
    raise ValueError(
        f"{cls.__qualname__} cannot be sent to the sandbox: JSON does not keep "
        f"{', '.join(sorted(changed)) or 'its fields'}. Secrets are masked in it; "
        "declare a field with `exclude=True` and a default to keep it on the host"
    )


def context_module(ctx: InvocationContext) -> tuple[str, Path | None]:
    """The module the sandbox imports the class of `ctx` from, with its file if it
    is the script being run."""
    name = type(ctx).__module__
    script = running_script() if name in MAIN else None
    return script or (name, None)


def _same(sent: Any, received: Any) -> bool:
    """Whether two dumped values are equal, where a tuple may have become a list."""
    if isinstance(sent, dict) and isinstance(received, dict):
        return sent.keys() == received.keys() and all(
            _same(value, received[key]) for key, value in sent.items()
        )
    if isinstance(sent, (list, tuple)) and isinstance(received, (list, tuple)):
        return len(sent) == len(received) and all(
            map(_same, sent, received, strict=True)
        )
    return bool(sent == received)


def decode_context(data: ContextData) -> InvocationContext:
    """Rebuild a context, importing the class it names: only for data from the host."""
    cls = import_object(data.cls)
    if not (isinstance(cls, type) and issubclass(cls, InvocationContext)):
        raise TypeError(f"'{data.cls}' is not an InvocationContext")
    return cls.model_validate(data.fields, by_alias=False, by_name=True)
