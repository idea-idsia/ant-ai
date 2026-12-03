from __future__ import annotations

from pathlib import Path

import pytest
from loguru import logger

from ant_ai.skills.loader import SkillLoader

DATA_DIR = Path(__file__).parent / "data" / "skills"


def _write_skill_md(skill_dir: Path, content: str) -> None:
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(content)


def _minimal_skill_md(name: str = "my-skill", description: str = "A skill.") -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\n\nDo something."


@pytest.mark.parametrize(
    ("folder", "content"),
    [
        ("no-fm", "Just instructions, no frontmatter."),
        ("bad-yaml", "---\n: :\n---\n\nInstructions."),
        ("no-name", "---\ndescription: A skill.\n---\n\nInstructions."),
        ("no-desc", "---\nname: no-desc\n---\n\nInstructions."),
        ("Bad--Name", "---\nname: Bad--Name\ndescription: A skill.\n---\n\nx"),
        ("actual-dir", "---\nname: other-name\ndescription: A skill.\n---\n\nx"),
    ],
    ids=[
        "no-frontmatter",
        "invalid-yaml",
        "missing-name",
        "missing-description",
        "invalid-name",
        "name-differs-from-folder",
    ],
)
@pytest.mark.parametrize("direct", [False, True], ids=["in-parent", "direct"])
def test_invalid_skills_are_skipped(
    tmp_path: Path, folder: str, content: str, direct: bool
):
    _write_skill_md(tmp_path / folder, content)
    target = tmp_path / folder if direct else tmp_path
    assert SkillLoader(target).load() == []


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param(lambda p: None, id="missing-dir"),
        pytest.param(lambda p: p.mkdir() or (p / "f.md").write_text("x"), id="file"),
        pytest.param(lambda p: (p / "some-skill").mkdir(parents=True), id="no-md"),
    ],
)
def test_folders_without_skills_load_nothing(tmp_path: Path, setup):
    target = tmp_path / "skills"
    setup(target)
    assert SkillLoader(target).load() == []


def test_load_parses_a_full_skill(tmp_path: Path):
    content = (
        "---\n"
        "name: full-skill\n"
        "description: A full skill.\n"
        "license: Apache-2.0\n"
        "compatibility: Requires Python 3.14\n"
        "metadata:\n"
        "  author: example-org\n"
        "  version: '1.0'\n"
        "allowed-tools: Bash(git:*) Bash(jq:*) Read\n"
        "---\n\n"
        "Instructions here."
    )
    _write_skill_md(tmp_path / "full-skill", content)
    [s] = SkillLoader(tmp_path).load()
    assert s.name == "full-skill"
    assert s.description == "A full skill."
    assert s.instructions == "Instructions here."
    assert s.skill_dir == (tmp_path / "full-skill").resolve()
    assert s.license == "Apache-2.0"
    assert s.compatibility == "Requires Python 3.14"
    assert s.metadata == {"author": "example-org", "version": "1.0"}
    assert s.allowed_tools == ["Bash(git:*)", "Bash(jq:*)", "Read"]
    assert s.scripts == []


def test_load_collects_scripts_from_scripts_subdir(tmp_path: Path):
    skill_dir = tmp_path / "scripted"
    _write_skill_md(skill_dir, _minimal_skill_md(name="scripted"))
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "run.py").write_text("print('hello')")
    (skill_dir / "scripts" / "helper.sh").write_text("echo hi")

    [skill] = SkillLoader(tmp_path).load()
    assert [p.name for p in skill.scripts] == ["helper.sh", "run.py"]


def test_load_multiple_skills_sorted_by_folder_name(tmp_path: Path):
    for name in ["zebra-skill", "alpha-skill", "middle-skill"]:
        _write_skill_md(tmp_path / name, _minimal_skill_md(name=name))
    skills = SkillLoader(tmp_path).load()
    assert [s.name for s in skills] == ["alpha-skill", "middle-skill", "zebra-skill"]


def test_a_list_of_paths_merges_parent_and_direct_folders_in_order(tmp_path: Path):
    _write_skill_md(tmp_path / "a" / "beta-skill", _minimal_skill_md("beta-skill"))
    _write_skill_md(tmp_path / "greet", _minimal_skill_md("greet"))
    skills = SkillLoader([tmp_path / "a", tmp_path / "greet"]).load()
    assert [s.name for s in skills] == ["beta-skill", "greet"]


@pytest.fixture
def warnings():
    warnings: list[str] = []
    handler = logger.add(lambda m: warnings.append(m), level="WARNING")
    yield warnings
    logger.remove(handler)


def test_duplicate_skill_names_keep_the_first_directory_and_warn(
    tmp_path: Path, warnings: list[str]
):
    for d in ("a", "b"):
        _write_skill_md(tmp_path / d / "dup-skill", _minimal_skill_md("dup-skill"))
    skills = SkillLoader([tmp_path / "a", tmp_path / "b"]).load()
    assert [s.skill_dir for s in skills] == [(tmp_path / "a" / "dup-skill").resolve()]
    [warning] = warnings
    assert "dup-skill" in warning


@pytest.mark.parametrize(
    "paths",
    [
        pytest.param(["skills", "skills"], id="same-dir-twice"),
        pytest.param(["skills", "skills/dup-skill"], id="parent-and-direct"),
    ],
)
def test_the_same_skill_folder_loaded_twice_loads_once_without_warning(
    tmp_path: Path, warnings: list[str], paths: list[str]
):
    _write_skill_md(tmp_path / "skills" / "dup-skill", _minimal_skill_md("dup-skill"))
    skills = SkillLoader([tmp_path / p for p in paths]).load()
    assert [s.name for s in skills] == ["dup-skill"]
    assert warnings == []


def test_bundled_fixture_skill_loads_with_its_script():
    [skill] = SkillLoader(DATA_DIR).load()
    assert skill.name == "csv-to-markdown"
    assert [p.name for p in skill.scripts] == ["csv_to_markdown.py"]
