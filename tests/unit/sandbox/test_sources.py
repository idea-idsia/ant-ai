"""Which files of this machine enter a sandbox."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from ant_ai.sandbox.sources import Sources

FILES = {
    "src/shop/__init__.py": "",
    "src/shop/tools.py": (
        "from typing import TYPE_CHECKING\n"
        "import json, pydantic, ant_ai\n"
        "from . import prices\n"
        "from shop.deep.er import thing\n"
        "if TYPE_CHECKING:\n    from shop import only_types\n"
        "def late():\n    import shop.late\n"
    ),
    "src/shop/prices.py": "",
    "src/shop/late.py": "",
    "src/shop/only_types.py": "",
    "src/shop/unrelated.py": "",
    "src/shop/deep/__init__.py": "",
    "src/shop/deep/er.py": "thing = 1",
    "data/answers.jsonl": "{}",
    "data/api_key.json": "{}",
    "run-me.py": "import shop.prices",
    ".env": "A=1",
}


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "project"
    for name, text in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    monkeypatch.syspath_prepend(root / "src")
    return root


def test_only_the_modules_a_tool_imports_are_copied(project: Path):
    sources = Sources(project)
    sources.add_modules({"shop.tools": None, "json": None, "builtins": None})
    assert sorted(sources.take()) == [
        "src/shop/__init__.py",
        "src/shop/deep/__init__.py",
        "src/shop/deep/er.py",
        "src/shop/late.py",
        "src/shop/prices.py",
        "src/shop/tools.py",
    ]
    assert sources.paths == ["src"]


def test_the_script_being_run_is_copied_by_its_file(project: Path):
    sources = Sources(project)
    sources.add_modules({"run-me": project / "run-me.py"})
    assert "run-me.py" in sources.take()
    assert sources.paths == [".", "src"]


def test_files_are_taken_once_and_again_after_a_failure(project: Path):
    sources = Sources(project)
    sources.add_modules({"shop.prices": None})
    assert len(sources.take()) == 2
    assert not sources.take()
    sources.add_modules({"shop.late": None, "shop.prices": None})
    assert list(sources.take()) == ["src/shop/late.py"]
    sources.give_back()
    assert len(sources.take()) == 3


def test_code_from_outside_the_project(project: Path, tmp_path: Path):
    sources = Sources(tmp_path / "elsewhere")
    sources.add_modules({"shop.prices": None})
    files = sources.take()
    [path] = sources.paths
    assert path.startswith(".outside/")
    assert files[f"{path}/shop/prices.py"] == (project / "src/shop/prices.py").resolve()


def test_a_package_linked_under_another_name(project: Path):
    (project / "src/store").symlink_to("shop")
    sources = Sources(project)
    sources.add_modules({"store.prices": None})
    assert sorted(sources.take()) == [
        ".outside/renamed/store/__init__.py",
        ".outside/renamed/store/prices.py",
    ]


def test_included_files_come_without_secrets(project: Path):
    sources = Sources(project, ["data", "run-me.py"])
    sources.add_modules({})
    assert sorted(sources.take()) == ["data/answers.jsonl", "run-me.py"]
    with pytest.raises(ValueError, match="nope is not in"):
        Sources(project, ["nope"]).add_modules({})
    with pytest.raises(ValueError, match="is not in"):
        Sources(project, ["../other"]).add_modules({})


def test_what_git_ignores_comes_only_if_named(project: Path):
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    (project / ".gitignore").write_text("data/\n")
    everything = Sources(project, ["."])
    everything.add_modules({})
    files = everything.take()
    assert "src/shop/unrelated.py" in files
    assert "data/answers.jsonl" not in files
    assert ".env" not in files
    named = Sources(project, ["data"])
    named.add_modules({})
    assert list(named.take()) == ["data/answers.jsonl"]


def test_a_folder_keeps_its_place(project: Path, tmp_path: Path):
    inside = Sources(project).add_folder(project / "data")
    assert inside.as_posix().endswith("/project/data")
    outside = Sources(tmp_path / "x").add_folder(project / "data")
    assert outside.name == "data"
    assert ".outside" in outside.as_posix()
