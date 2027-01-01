"""What the A2A client and server share: how ant-ai events travel in A2A metadata."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from a2a.types import AgentCard, AgentExtension
from google.protobuf import json_format
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from ant_ai.core.events import AnyEvent

EXTENSION_URI = "https://idea.idsia.ch/ant-ai/docs/multi-agent/a2a-extension/"
"""The ant-ai A2A extension: the metadata keys below, documented at this URI."""

EVENT_KEY = f"{EXTENSION_URI}event"
"""Metadata key of the ant-ai event a message, status update or artifact carries."""

CHECKPOINT_KEY = f"{EXTENSION_URI}compressionCheckpoint"
"""Metadata key of the compressed history a synthetic agent message carries."""

CONTEXT_USAGE_KEY = f"{EXTENSION_URI}contextUsage"
"""Metadata key of the tokens the model reported for a task's conversation."""

# Un-namespaced keys of ant-ai 1.15 and earlier: still read, so conversations
# those versions stored keep working, and the event key is still written, so
# callers on those versions keep seeing events.
LEGACY_EVENT_KEY = "event"
LEGACY_CHECKPOINT_KEY = "compressionCheckpoint"

AGENT_ONLY_KEYS: frozenset[str] = frozenset(
    {
        EVENT_KEY,
        CHECKPOINT_KEY,
        CONTEXT_USAGE_KEY,
        LEGACY_EVENT_KEY,
        LEGACY_CHECKPOINT_KEY,
    }
)
"""Metadata keys only the agent writes; the server drops them from callers' messages."""

current_session_id: ContextVar[str] = ContextVar("current_session_id")
"""The session of the A2A request being served, for tools that call other agents."""


class A2AMetadata(BaseModel):
    """Metadata for A2A interactions, dumped under the extension's keys."""

    model_config = ConfigDict(
        frozen=True, validate_by_name=True, serialize_by_alias=True
    )

    event: AnyEvent | None = Field(default=None, alias=EVENT_KEY)

    @model_serializer(mode="wrap")
    def _with_legacy_key(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict) and EVENT_KEY in data:
            data[LEGACY_EVENT_KEY] = data[EVENT_KEY]
        return data


def metadata_value(metadata: Any, key: str, legacy_key: str = "") -> Any:
    """The value of `key` in A2A `metadata`, else of its pre-namespacing `legacy_key`."""
    md: dict[str, Any] = json_format.MessageToDict(metadata) if metadata else {}
    return md.get(key, md.get(legacy_key))


def with_extension(card: AgentCard) -> AgentCard:
    """`card`, declaring the ant-ai extension if it does not already.

    The extension is optional (`required=False`): a peer that does not know it
    ignores the metadata and still reads the text.
    """
    if any(ext.uri == EXTENSION_URI for ext in card.capabilities.extensions):
        return card
    declared = AgentCard()
    declared.CopyFrom(card)
    declared.capabilities.extensions.append(
        AgentExtension(
            uri=EXTENSION_URI,
            description=(
                "ant-ai events (tool calls and results, reasoning, answers, questions) in the metadata of messages, status updates and artifacts, and compressed history, under keys prefixed with this URI."
            ),
            required=False,
        )
    )
    return declared
