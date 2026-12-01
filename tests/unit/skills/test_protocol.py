from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ant_ai.skills.protocol import AgentSkill


def _make_skill(**overrides) -> AgentSkill:
    defaults = {
        "name": "my-skill",
        "description": "A valid skill.",
        "instructions": "Do something.",
        "skill_dir": Path("/tmp/my-skill"),
    }
    return AgentSkill(**(defaults | overrides))


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "my-skill"},
        {"name": "a"},
        {"name": "skill123"},
        {"name": "a" * 64},
        {"description": "x" * 1024},
        {"compatibility": "x" * 500},
    ],
    ids=["hyphen", "one-char", "digits", "name-max", "description-max", "compat-max"],
)
def test_valid_fields_are_accepted(fields: dict):
    skill = _make_skill(**fields)
    for key, value in fields.items():
        assert getattr(skill, key) == value


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "My-Skill"},
        {"name": "-bad"},
        {"name": "bad-"},
        {"name": "bad--name"},
        {"name": "a" * 65},
        {"description": ""},
        {"description": "x" * 1025},
        {"compatibility": "x" * 501},
    ],
    ids=[
        "uppercase",
        "leading-hyphen",
        "trailing-hyphen",
        "double-hyphen",
        "name-too-long",
        "empty-description",
        "description-too-long",
        "compat-too-long",
    ],
)
def test_invalid_fields_are_rejected(fields: dict):
    with pytest.raises(ValidationError):
        _make_skill(**fields)
