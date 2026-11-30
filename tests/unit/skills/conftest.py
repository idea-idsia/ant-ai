from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def make_skill(tmp_path: Path):
    """Write a skill folder under one skills directory; returns that directory."""
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()

    def _factory(
        name: str = "my-skill",
        description: str = "Does something useful.",
        instructions: str = "Follow these steps carefully.",
        allowed_tools: list[str] | None = None,
    ) -> Path:
        skill_dir = skills_dir / name
        skill_dir.mkdir(exist_ok=True)
        frontmatter = f"name: {name}\ndescription: {description}"
        if allowed_tools:
            frontmatter += f"\nallowed-tools: {' '.join(allowed_tools)}"
        (skill_dir / "SKILL.md").write_text(
            f"---\n{frontmatter}\n---\n{instructions}\n"
        )
        return skills_dir

    return _factory
