from __future__ import annotations

import pytest

from ant_ai.acp.server.commands import ACPCommand, parse_slash_command


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/skill install greet", ("skill", "install greet")),
        ("/compact", ("compact", "")),
        ("  /compact  ", ("compact", "")),
        ("/run\nmulti line body", ("run", "multi line body")),
        ("/plan   ship it  ", ("plan", "ship it")),
        ("plain text, no command", (None, "")),
        ("/etc/hosts", (None, "")),  # bare path, not a command
        ("/", (None, "")),
        ("", (None, "")),
        ("please run /compact later", (None, "")),  # command must be leading
    ],
)
def test_parse_slash_command(text: str, expected: tuple[str | None, str]) -> None:
    assert parse_slash_command(text) == expected


def test_code_command_requires_handler() -> None:
    with pytest.raises(ValueError, match="requires a handler"):
        ACPCommand(name="x", description="d", kind="code")


@pytest.mark.parametrize(
    ("template", "args", "expanded"),
    [
        ("Plan for:\n{args}", "ship it", "Plan for:\nship it"),
        (None, "hello {world}", "hello {world}"),
        ("<<{args}>>", '{"k": 1}', '<<{"k": 1}>>'),
    ],
    ids=["template", "no-template", "braces-in-args"],
)
def test_expand(template, args, expanded) -> None:
    cmd = ACPCommand(name="p", description="d", kind="prompt", template=template)
    assert cmd.expand(args) == expanded


@pytest.mark.parametrize(
    ("hint", "expected_hint"),
    [("install <name>", "install <name>"), (None, None)],
    ids=["with-hint", "without-hint"],
)
def test_to_available_command(hint, expected_hint) -> None:
    ac = ACPCommand(
        name="skill", description="manage skills", input_hint=hint
    ).to_available_command()
    assert (ac.name, ac.description) == ("skill", "manage skills")
    assert (ac.input.root.hint if ac.input else None) == expected_hint
