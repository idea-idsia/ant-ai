from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import typing
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast, overload

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    create_model,
    model_serializer,
    model_validator,
)

from ant_ai.core.message import ToolCall

if TYPE_CHECKING:
    from ant_ai.tools.owner import ToolOwner

current_tool_call: ContextVar[ToolCall | None] = ContextVar(
    "current_tool_call", default=None
)
"""The tool call being executed, set by `ToolStep` while its hooks and its tool run."""

TOOL_NAME: re.Pattern[str] = re.compile(r"[A-Za-z0-9_-]{1,64}")
"""The tool names every LLM provider accepts."""

_CUT_HINT: str = "call the tool again with narrower arguments to get less"


def serialize_result(res: Any) -> str:
    """Serialize a tool result to a JSON string or plain string.

    Args:
        res: The raw value returned by a tool.

    Returns:
        A JSON string for Pydantic models, dicts, and lists; `str(res)` otherwise.
    """
    if isinstance(res, BaseModel):
        return res.model_dump_json()
    if isinstance(res, (dict, list)):
        return json.dumps(res)
    return str(res)


def truncate(
    text: str,
    max_chars: int,
    *,
    keep: Literal["start", "end", "both"] = "both",
    hint: str | None = None,
) -> str:
    """Cut `text` to `max_chars` characters, with a note of how many were left out.

    A helper for `Tool.process_output`. The note, and `hint` if given, tell the
    model that the result was cut and how to get the rest.

    Args:
        text: The text to cut.
        max_chars: The most characters of `text` to keep; the note comes on top.
        keep: Which part to keep: the start, the end, or half of each.
        hint: How the model can get the part left out.

    Returns:
        `text` itself when it fits, otherwise the part kept and the note.
    """
    left_out: int = len(text) - max_chars
    if left_out <= 0:
        return text
    note: str = f"[… {left_out:,} characters left out{f': {hint}' if hint else ''} …]"
    if keep == "start":
        return f"{text[:max_chars]}\n{note}"
    if keep == "end":
        return f"{note}\n{text[left_out:]}"
    head: int = max_chars // 2
    return f"{text[:head]}\n{note}\n{text[len(text) - (max_chars - head) :]}"


def to_tool_name(text: str) -> str:
    """Return `text`, a name given by another system, as one matching `TOOL_NAME`.

    Other characters become `_`. A name that is too long is cut and ends with a
    hash of the whole, so two long names stay apart.
    """
    name: str = re.sub(r"[^A-Za-z0-9_-]", "_", text)
    if len(name) <= 64:
        return name
    return f"{name[:55]}_{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def _is_public_callable(name: str, value: Any) -> bool:
    if name.startswith("_"):
        return False
    if isinstance(value, (staticmethod, classmethod)):
        return True
    return inspect.isfunction(value)


def _inline_simple_refs_in_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """
    For simple Pydantic v2 schemas that use `$defs` + `$ref` for enums (and
    similar), inline the referenced definition into the property schema.

    This is mainly to make OpenAI tool schemas nicer to consume:
    - turn
        "color": { "$ref": "#/$defs/Color" }
      with
        "$defs": { "Color": { "type": "string", "enum": [...] } }
      into
        "color": { "type": "string", "enum": [...] }
    """
    defs = schema.get("$defs")
    props = schema.get("properties")

    if not (isinstance(defs, dict) and isinstance(props, dict)):
        return schema

    for prop_name, prop_schema in list(props.items()):
        if not isinstance(prop_schema, dict):
            continue

        ref = cast("dict[str, Any]", prop_schema).get("$ref")
        if not (isinstance(ref, str) and ref.startswith("#/$defs/")):
            continue

        def_name = ref.split("/")[-1]
        def_schema = defs.get(def_name)
        if not isinstance(def_schema, dict):
            continue

        # Start with the definition (e.g. type + enum)
        merged: dict[str, Any] = def_schema.copy()
        # Overlay any extra keys on the property, excluding $ref
        for k, v in prop_schema.items():
            if k != "$ref":
                merged[k] = v

        props[prop_name] = merged

    return schema


def _hide_extra_rule(schema: dict[str, Any]) -> None:
    schema.pop("additionalProperties", None)


def _extra_rule(func: Callable[..., Any]) -> Literal["allow", "forbid"]:
    """Whether `func` takes arguments it does not name, as a Pydantic `extra` setting."""
    params = inspect.signature(func).parameters.values()
    takes_any: bool = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    return "allow" if takes_any else "forbid"


def _build_args_model_from_signature(
    func: Callable[..., Any], model_name: str
) -> type[BaseModel]:
    sig = inspect.signature(func)

    type_hints: dict[str, Any] = {}
    if hasattr(func, "__annotations__"):
        try:
            type_hints: dict[str, Any] = typing.get_type_hints(func)
        except Exception:
            type_hints: dict[str, Any] = {}

    fields: dict[str, tuple[Any, Any]] = {}
    for name, param in sig.parameters.items():
        if name in ("self", "cls", "ctx"):
            continue
        if param.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            continue

        ann = type_hints.get(name, Any)
        default = ... if param.default is inspect.Parameter.empty else param.default

        fields[name] = (ann, Field(default=default))

    config = ConfigDict(
        extra=_extra_rule(func),
        # Models often send a number for a text such as a postcode.
        coerce_numbers_to_str=True,
        json_schema_extra=_hide_extra_rule,
    )
    ArgsModel = create_model(model_name, __config__=config, **fields)  # type: ignore

    orig_model_json_schema = ArgsModel.model_json_schema.__func__

    @classmethod
    def _inlining_model_json_schema(
        cls,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Call the original implementation first
        schema = orig_model_json_schema(cls, *args, **kwargs)
        # Then post-process to inline simple $ref definitions
        return _inline_simple_refs_in_schema(schema)

    # Replace the classmethod on the dynamic model
    ArgsModel.model_json_schema = _inlining_model_json_schema

    return ArgsModel


class ToolError(Exception):
    """Raised by a tool to report a failure the model can recover from.

    Tools signal failure by raising, not by returning an error string: `ToolStep`
    turns any exception into an `ERROR: ...` result for the model and marks the
    call `is_error=True`, whereas a returned value is a success -- the step does
    not inspect content. `ToolError` names the expected case, where the message
    is written for the model; unexpected exceptions take the same path.

    MCP tools raise it when the server answers with `isError`.
    """


class Tool(BaseModel):
    """
    Single public abstraction for tools.

    Usage patterns:

    1) Subclass for *namespaces* (methods → tools "ClassName_method"):

    ```python
    class Math(Tool):
        def add(self, x: int, y: int) -> int: ...
        def mul(self, x: int, y: int) -> int: ...
    ```

    2) Decorate functions with @tool:

    ```python
    @tool
    def ping(host: str) -> str: ...
    ```

    3) MCP tools loaded via `mcp_tools_from_url(...)`:

    ```python
    tools = await mcp_tools_from_url("http://localhost:8000/mcp")
    # returns list[Tool] that proxy to MCP tools
    ```

    Internally, a Tool is either:

    - a *namespace* (class-based, many methods)
    - a *single-callable* Python tool (function-based)
    - or a proxy for an MCP tool (created via `mcp_tools_from_url`)

    Notes:
        When defining a namespace tool, so as a subclass of Tool, the documentation of the class itself is not used by the agent. Instead, it's the documentation of each method that is used.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str | None = Field(default=None, description="Tool name.")
    description: str | None = Field(
        default=None,
        description="Tool description. Is used by the LLM to decide whether to call or not the specific tool.",
    )
    parameters: dict[str, Any] | None = Field(
        default=None,
        description="The parameters needed by the tool. This is a self-constructed field.",
    )
    max_output_chars: int | None = Field(
        default=50_000,
        ge=1,
        description="The most characters of a result that reach the model (see "
        "`process_output`). None for no limit.",
    )

    delegable: ClassVar[bool] = True
    """Whether the owning agent may hand this tool to a subagent."""

    _func: Callable[..., Any] | None = PrivateAttr(default=None)
    __namespace_methods__: list[str] = []
    _func_signature: inspect.Signature | None = PrivateAttr(default=None)
    _args_model: type[BaseModel] | None = PrivateAttr(default=None)
    _wants_ctx: bool = PrivateAttr(default=False)
    # The class-based tool a method tool belongs to, and the method's name.
    _method_of: tuple[Tool, str] | None = PrivateAttr(default=None)
    # The tool that is not delegable this one was bound from.
    _bound_from: Tool | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _set_defaults(self) -> Tool:
        if self.name is None:
            self.name: str = self.__class__.__name__

        if self.description is None:
            doc: str = inspect.getdoc(self.__class__) or ""
            self.description = doc.strip() or ""

        if self.parameters is None:
            self.parameters: dict[str, Any] = {"type": "object", "properties": {}}

        return self

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        When you subclass Tool, this inspects the class body and collects
        all public callables as "namespace methods".

        Namespace methods declared on an intermediate Tool-subclass ancestor
        (e.g. a shared base class's own tool methods) are inherited even when
        a concrete subclass doesn't redefine them —
        only methods first introduced on `Tool`/`BaseModel` itself, or on a
        non-Tool mixin (e.g. an abstract protocol's own methods), are excluded.
        """
        super().__init_subclass__(**kwargs)
        inherited_names: set[str] = {
            name for klass in cls.__mro__[1:] for name in klass.__dict__
        }
        own_methods: list[str] = [
            name
            for name, value in cls.__dict__.items()
            if _is_public_callable(name, value) and name not in inherited_names
        ]
        inherited_namespace_methods: list[str] = []
        for klass in cls.__mro__[1:]:
            existing = klass.__dict__.get("__namespace_methods__")
            if existing:
                inherited_namespace_methods = list(existing)
                break
        cls.__namespace_methods__: list[str] = list(
            dict.fromkeys(own_methods + inherited_namespace_methods)
        )

    def bind_to(self, owner: ToolOwner) -> Tool:
        """Return the tool to register with the agent `owner`: by default this one.

        Override it for a tool that depends on its agent, such as one that reads
        the agent's skills or creates subagents of it. One tool can be bound to
        several agents, so do not keep `owner` on it.
        """
        return self

    def _call_func(self, *args: Any, **kwargs: Any) -> Any:
        """
        Internal: call self._func with positional + keyword args,
        normalized via the underlying function's signature.
        """
        if self._func is None:
            raise RuntimeError("Cannot invoke a namespace Tool directly.")

        # Lazily cache the signature
        if self._func_signature is None:
            self._func_signature = inspect.signature(self._func)

        bound = self._func_signature.bind_partial(*args, **kwargs)
        return self._func(*bound.args, **bound.kwargs)

    def _validated_args(self, args: dict[str, Any]) -> dict[str, Any]:
        """The arguments of a call as the types the function declares.

        Arguments the model left out are left out here too, so the function's own
        defaults apply. A tool without an args model, such as an MCP one, gets
        `args` as they are.

        Raises:
            ToolError: If the arguments do not fit, naming each one that does not.
        """
        if self._args_model is None:
            return args
        try:
            valid: BaseModel = self._args_model.model_validate(args)
        except ValidationError as exc:
            problems: str = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
            )
            raise ToolError(f"Invalid arguments: {problems}") from exc
        # The fields last: an extra can have the name of a field with an alias.
        values: dict[str, Any] = {**(valid.model_extra or {}), **valid.__dict__}
        return {k: v for k, v in values.items() if k in valid.model_fields_set}

    def process_output(self, output: Any, name: str, args: dict[str, Any]) -> Any:
        """What of one result of this tool reaches the model.

        Called with every result before it goes into the conversation; the
        trace keeps the result as the tool returned it. By default a result
        longer than `max_output_chars`, once serialized, keeps its start and its
        end, with a note of how much was left out. Override it to cut a result
        in another way (see `truncate`), or to change it in any other way.

        Args:
            output: The result, as the tool returned it.
            name: The tool's name; for a class-based tool, the method's name.
            args: The arguments of the call.

        Returns:
            What the model gets, serialized as a result is.
        """
        if self.max_output_chars is None:
            return output
        text: str = serialize_result(output)
        if len(text) <= self.max_output_chars:
            return output
        return truncate(text, self.max_output_chars, hint=_CUT_HINT)

    def _output_for_model(self, output: Any, args: dict[str, Any]) -> str:
        """Serialize what `process_output` keeps of `output`; a method tool uses its class's."""
        owner, name = self._method_of or (self, self.name or "")
        return serialize_result(owner.process_output(output, name, args))

    @property
    def is_namespace(self) -> bool:
        """
        True if this Tool is a namespace (class with methods),
        False if it's a single-callable tool created by @tool or MCP.
        """
        return (
            bool(getattr(self.__class__, "__namespace_methods__", []))
            and self._func is None
        )

    @property
    def wants_context(self) -> bool:
        """
        True if this tool's underlying function declares a `ctx` parameter.

        `ToolStep` injects the real `InvocationContext` for such tools at
        call time; `ctx` is never exposed in the LLM-facing JSON schema.
        """
        return self._wants_ctx

    @classmethod
    def _from_function(
        cls,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        args_model: type[BaseModel] | None = None,
    ) -> Tool:
        tool_name: str = name or getattr(func, "__name__", None) or ""

        if args_model is None:
            args_model = _build_args_model_from_signature(func, f"{tool_name}_Args")

        schema = args_model.model_json_schema()
        schema.setdefault("type", "object")
        if "extra" not in args_model.model_config:
            args_model = create_model(
                args_model.__name__,
                __base__=args_model,
                __cls_kwargs__={"extra": _extra_rule(func)},
            )

        inst = cls(
            name=tool_name,
            description=(description or inspect.getdoc(func) or "").strip(),
            parameters=schema,
        )
        inst._func = func
        inst._args_model = args_model
        inst._wants_ctx = "ctx" in inspect.signature(func).parameters
        return inst

    def _expand_namespace(self) -> list[Tool]:
        """
        For a namespace Tool (class-based), build a list of
        single-callable Tools named "ClassName_method".
        """
        tools: list[Tool] = []
        ns: str = self.name or self.__class__.__name__

        for method_name in self.__class__.__namespace_methods__:
            bound = getattr(self, method_name)
            doc = (
                inspect.getdoc(bound)
                or inspect.getdoc(getattr(self.__class__, method_name))
                or ""
            )

            method_tool: Tool = Tool._from_function(
                func=bound,
                name=f"{ns}_{method_name}",
                description=doc.strip() or f"Method {method_name} on {ns}",
            )
            method_tool._method_of = (self, method_name)
            tools.append(method_tool)

        return tools

    def invoke(self, *args, **kwargs: Any) -> Any:
        """
        Synchronous invocation.

        For plain Python tools, this returns the result directly.
        For MCP-backed tools, this returns a coroutine; you should use
        `await tool.ainvoke(...)` in async code.
        """
        if self._func is None:
            raise RuntimeError("Cannot invoke a namespace Tool directly.")
        return self._call_func(*args, **kwargs)

    async def ainvoke(self, *args, **kwargs: Any) -> Any:
        """
        Asynchronous invocation.

        - If the underlying tool is async → await it directly.
        - If it's sync → run it in a thread executor so we don't block the loop.
        """
        if self._func is None:
            raise RuntimeError("Cannot invoke a namespace Tool directly.")

        if inspect.iscoroutinefunction(self._func):
            # Call it directly; don't go through invoke() to avoid double checks
            result: Any = self._call_func(*args, **kwargs)
            # result should already be a coroutine
            return await cast(Awaitable[Any], result)

        return await asyncio.to_thread(self._call_func, *args, **kwargs)

    @model_serializer
    def _serialize(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or "",
                "parameters": self.parameters or {"type": "object", "properties": {}},
            },
        }

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._func is None:
            raise RuntimeError("Cannot call a namespace Tool directly.")
        return self._call_func(*args, **kwargs)


@overload
def tool(_func: Callable[..., Any]) -> Tool: ...


@overload
def tool(
    _func: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    args_model: type[BaseModel] | None = None,
    max_output_chars: int | None = 50_000,
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    _func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    args_model: type[BaseModel] | None = None,
    max_output_chars: int | None = 50_000,
) -> Callable[[Callable[..., Any]], Tool] | Tool:
    """
    Decorator for *functions* that turns them into Tool instances.

    From the user's POV:

        @tool
        def ping(host: str) -> str: ...

        @tool(max_output_chars=5_000)
        def fetch(url: str) -> str: ...
    """

    def decorator(func: Callable[..., Any]) -> Tool:
        inst: Tool = Tool._from_function(
            func,
            name=name,
            description=description,
            args_model=args_model,
        )
        inst.max_output_chars = max_output_chars
        return inst

    if _func is not None:
        return decorator(_func)

    return decorator
