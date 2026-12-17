from __future__ import annotations

import pytest
from pydantic import Field, SecretStr

from ant_ai.core.types import InvocationContext
from ant_ai.sandbox.context import decode_context, encode_context
from ant_ai.sandbox.imports import import_object, object_path
from ant_ai.sandbox.messages import ContextData


def test_context_round_trip():
    ctx = InvocationContext(session_id="s", user_id="u")
    sent = ContextData.model_validate_json(encode_context(ctx).model_dump_json())
    assert decode_context(sent) == ctx


class Tenant(InvocationContext):
    tenant: str = Field(alias="tenantId")
    other: str = Field(default="", validation_alias="o", serialization_alias="O")


class Keyed(InvocationContext):
    token: SecretStr


class HostKeyed(InvocationContext):
    token: SecretStr | None = Field(default=None, exclude=True)


def test_aliases_and_tuples_survive():
    ctx = Tenant(session_id="s", tenantId="t", o="x", llm_settings={"stop": ("a",)})
    received = decode_context(encode_context(ctx))
    assert isinstance(received, Tenant)
    assert (received.tenant, received.other) == ("t", "x")
    assert received.llm_settings == {"stop": ["a"]}


def test_a_masked_secret_is_refused():
    with pytest.raises(ValueError, match="does not keep token"):
        encode_context(Keyed(session_id="s", token=SecretStr("real")))


def test_an_excluded_field_stays_on_the_host():
    sent = encode_context(HostKeyed(session_id="s", token=SecretStr("real")))
    assert "token" not in sent.fields
    assert decode_context(sent) == HostKeyed(session_id="s")


def test_class_without_an_import_path_is_refused():
    class Local(InvocationContext):
        pass

    with pytest.raises(ValueError, match="top level"):
        object_path(Local)


def test_decode_context_refuses_other_classes():
    with pytest.raises(TypeError):
        decode_context(ContextData(cls="builtins:dict", fields={}))


@pytest.mark.parametrize(
    ("path", "error"),
    [("os", ValueError), ("os:nothing", ImportError), ("no_such:x", ImportError)],
)
def test_import_object_errors(path: str, error: type[Exception]):
    with pytest.raises(error):
        import_object(path)
