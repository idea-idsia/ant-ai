from __future__ import annotations

import os
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any

from ant_ai.core.response import TokenUsage
from ant_ai.observer.integrations import _genai

_CAPTURE_ENV = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"
_IN_INVOCATION = "ant_ai.in_invocation"
_SCOPE = "ant_ai.scope"


def _capture_from_env() -> bool:
    return os.getenv(_CAPTURE_ENV, "").upper() in {"SPAN_ONLY", "SPAN_AND_EVENT"}


@dataclass
class _Scope:
    """A span the sink made current, and the context it replaced."""

    span: Any
    outer: Any
    ended: bool = False


def _live_context() -> Any:
    """The current context, without spans of the sink that have already ended.

    A stream abandoned without `aclose()` is closed from another task, which
    cannot take its span out of the context of the task that was reading it.
    """
    from opentelemetry import context as _ctx
    from opentelemetry.trace import get_current_span

    context = _ctx.get_current()
    while (
        isinstance(scope := _ctx.get_value(_SCOPE, context), _Scope)
        and scope.ended
        and get_current_span(context) is scope.span
    ):
        context = scope.outer
    return context


class _OTelSpan:
    """The handle `OTelSink.span` yields."""

    def __init__(self, span: Any, operation: str | None, capture_content: bool) -> None:
        self.span = span
        self.operation = operation
        self.capture_content = capture_content

    def update(self, **fields: Any) -> None:
        """Record the fields on the span, mirroring `span()`'s own attributes."""
        from opentelemetry.trace import StatusCode

        try:
            # A model reported after the call is the one that answered it.
            if "model" in fields:
                fields["response_model"] = fields.pop("model")
            self.span.set_attributes(_genai.attributes(fields))
            usage = fields.get("usage")
            if isinstance(usage, TokenUsage):
                self.span.set_attributes(_genai.usage_attributes(usage))
            if self.capture_content:
                self.span.set_attributes(
                    _genai.content_attributes(self.operation, fields)
                )
            if str(fields.get("level", "")).upper() == "ERROR":
                self.span.set_attribute("error.type", "_OTHER")
                self.span.set_status(
                    StatusCode.ERROR, str(fields.get("status_message") or "")
                )
        except Exception:
            pass


class OTelSink:
    """Creates OpenTelemetry spans that follow the GenAI semantic conventions.

    Workflows, agents, model calls and tool calls become nested
    `invoke_workflow`, `invoke_agent`, `chat` and `execute_tool` spans.

    Args:
        tracer: The OpenTelemetry tracer that creates the spans.
        capture_content: Whether to record prompts, replies, tool arguments and
            tool results, which may hold private data. When not given, read from
            `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` (`SPAN_ONLY` or
            `SPAN_AND_EVENT` turn it on), and off otherwise.
    """

    def __init__(self, tracer: Any, *, capture_content: bool | None = None) -> None:
        self.tracer = tracer
        self.capture_content: bool = (
            capture_content if capture_content is not None else _capture_from_env()
        )

    async def event(self, name: str, **fields) -> None:
        """Attach a named event to the currently active OTel span."""
        try:
            from opentelemetry import trace

            span = trace.get_current_span()
            if span.is_recording():
                attributes = _genai.attributes(fields)
                if self.capture_content:
                    attributes |= _genai.content_attributes(None, fields)
                span.add_event(name, attributes=attributes)
        except Exception:
            pass

    async def exception(self, name: str, error: Exception, **fields) -> None:
        """Record an exception on the currently active OTel span."""
        try:
            from opentelemetry import trace

            span = trace.get_current_span()
            if span.is_recording():
                span.record_exception(error)
                _set_error(span, error)
        except Exception:
            pass

    def propagation_headers(self) -> dict[str, str]:
        from opentelemetry.propagate import inject as _inject

        carrier: dict[str, str] = {}
        _inject(carrier)
        return carrier

    @contextmanager
    def attach_propagation_context(self, headers: dict[str, str]):
        from opentelemetry import context as _ctx
        from opentelemetry.propagate import extract as _extract

        token = _ctx.attach(_extract(headers))
        try:
            yield
        finally:
            _ctx.detach(token)

    @asynccontextmanager
    async def span(self, name: str, **attrs):
        """Open an OTel span, current for the duration of the async with block."""
        from opentelemetry import context as _ctx
        from opentelemetry.trace import SpanKind, set_span_in_context

        op = _genai.operation(attrs.get("as_type"))
        previous = _live_context()
        attributes = _genai.operation_attributes(op, name) | _genai.attributes(attrs)
        if op in _genai.INVOCATIONS and not _ctx.get_value(_IN_INVOCATION, previous):
            attributes["gen_ai.agent.invocation.root"] = True
        if self.capture_content:
            attributes |= _genai.content_attributes(op, attrs)

        span = self.tracer.start_span(
            _genai.span_name(op, name, attrs),
            kind=SpanKind.CLIENT if op == _genai.CHAT else SpanKind.INTERNAL,
            attributes=attributes,
            context=previous,
        )
        scope = _Scope(span, previous)
        current = _ctx.set_value(_SCOPE, scope, set_span_in_context(span, previous))
        if op in _genai.INVOCATIONS:
            current = _ctx.set_value(_IN_INVOCATION, True, current)
        # Restored by value, not with `detach(token)`: like `obs.bind`, the block
        # may be left from another task when an agent's stream is abandoned.
        _ctx.attach(current)
        try:
            yield _OTelSpan(span, op, self.capture_content)
        except Exception as exc:
            # The loop and the workflow report a failed step through `exception()`.
            if op not in _genai.INVOCATIONS:
                span.record_exception(exc)
            _set_error(span, exc)
            raise
        finally:
            scope.ended = True
            _ctx.attach(previous)
            span.end()


def _set_error(span: Any, error: Exception) -> None:
    from opentelemetry.trace import StatusCode

    span.set_attribute("error.type", type(error).__qualname__)
    span.set_status(StatusCode.ERROR, str(error))
