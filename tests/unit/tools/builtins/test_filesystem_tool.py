from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from ant_ai.tools import ToolError
from ant_ai.tools.builtins.filesystem_tool import FilesystemTool


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda fs: fs.read_file("../../etc/passwd"), id="read"),
        pytest.param(lambda fs: fs.read_file("/etc/passwd"), id="read-absolute"),
        pytest.param(lambda fs: fs.write_file("../../evil.txt", "x"), id="write"),
        pytest.param(lambda fs: fs.edit_file("../out.txt", "a", "b"), id="edit"),
        pytest.param(lambda fs: fs.list_dir("../../etc"), id="list_dir"),
        pytest.param(lambda fs: fs.search("root", path="../../"), id="search"),
    ],
)
def test_paths_outside_the_workspace_are_refused(
    fs_tool: FilesystemTool, call: Callable[[FilesystemTool], object]
) -> None:
    with pytest.raises(ToolError, match="escapes the workspace"):
        call(fs_tool)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        pytest.param(
            lambda fs: fs.read_file("missing.txt"), "file not found: missing.txt"
        ),
        pytest.param(
            lambda fs: fs.edit_file("missing.txt", "a", "b"),
            "file not found: missing.txt",
        ),
        pytest.param(lambda fs: fs.list_dir("nope"), "directory not found: nope"),
        pytest.param(lambda fs: fs.read_file("sub"), "Is a directory: sub"),
        pytest.param(lambda fs: fs.search("[invalid(regex"), "invalid regex"),
    ],
    ids=["read", "edit", "list_dir", "read-dir", "bad-regex"],
)
def test_failures_raise_tool_error(
    workspace: Path,
    fs_tool: FilesystemTool,
    call: Callable[[FilesystemTool], object],
    match: str,
) -> None:
    (workspace / "sub").mkdir()
    with pytest.raises(ToolError, match=match):
        call(fs_tool)


def test_write_file_creates_and_overwrites(
    workspace: Path, fs_tool: FilesystemTool
) -> None:
    assert fs_tool.write_file("a/b/f.txt", "é") == "Written 2 bytes to a/b/f.txt"
    assert (workspace / "a" / "b" / "f.txt").read_text(encoding="utf-8") == "é"
    fs_tool.write_file("a/b/f.txt", "new")
    assert (workspace / "a" / "b" / "f.txt").read_text(encoding="utf-8") == "new"


def test_list_dir_lists_recursively_with_directories_marked(
    workspace: Path, fs_tool: FilesystemTool
) -> None:
    assert fs_tool.list_dir() == []
    (workspace / "sub").mkdir()
    (workspace / "sub" / "x.py").touch()
    (workspace / "b.txt").touch()
    assert fs_tool.list_dir() == ["b.txt", "sub/", "sub/x.py"]
    assert fs_tool.list_dir("sub") == ["x.py"]


def test_search_reports_file_line_and_text(
    workspace: Path, fs_tool: FilesystemTool
) -> None:
    (workspace / "sub").mkdir()
    (workspace / "sub" / "a.py").write_text("x\nTARGET one\n", encoding="utf-8")
    (workspace / "b.py").write_text("TARGET two", encoding="utf-8")
    assert fs_tool.search("TARGET") == "b.py:1: TARGET two\nsub/a.py:2: TARGET one"
    assert fs_tool.search("TARGET", path="sub") == "sub/a.py:2: TARGET one"
    assert fs_tool.search("ZZZNOMATCH") == "No matches found"


@pytest.fixture
def deep(workspace: Path) -> Path:
    nested = workspace / "a" / "b"
    nested.mkdir(parents=True)
    (workspace / "top.txt").write_text("HIT", encoding="utf-8")
    (workspace / "a" / "mid.txt").write_text("HIT", encoding="utf-8")
    (nested / "low.txt").write_text("HIT", encoding="utf-8")
    return workspace


def test_list_dir_depth_limits_recursion(deep: Path, fs_tool: FilesystemTool) -> None:
    assert fs_tool.list_dir(depth=0) == ["a/", "top.txt"]
    assert fs_tool.list_dir(depth=1) == ["a/", "a/b/", "a/mid.txt", "top.txt"]


def test_search_depth_limits_recursion(deep: Path, fs_tool: FilesystemTool) -> None:
    assert fs_tool.search("HIT", depth=0) == "top.txt:1: HIT"
    assert fs_tool.search("HIT", depth=1) == "top.txt:1: HIT\na/mid.txt:1: HIT"


def test_gitignored_entries_are_hidden_from_list_dir_and_search(
    workspace: Path,
) -> None:
    (workspace / ".gitignore").write_text("build/\n*.log\n", encoding="utf-8")
    (workspace / "build").mkdir()
    (workspace / "build" / "out.txt").write_text("HIT", encoding="utf-8")
    (workspace / "debug.log").write_text("HIT", encoding="utf-8")
    (workspace / "app.py").write_text("HIT", encoding="utf-8")
    fs = FilesystemTool(workspace_root=str(workspace))

    assert fs.list_dir() == [".gitignore", "app.py"]
    assert fs.search("HIT") == "app.py:1: HIT"
    assert fs.read_file("debug.log") == "HIT"


@pytest.fixture()
def outside(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("outside")
    (directory / "secret.txt").write_text("SECRET", encoding="utf-8")
    return directory


def test_symlinks_out_of_the_workspace_are_skipped(
    workspace: Path, outside: Path, fs_tool: FilesystemTool
) -> None:
    (workspace / "linkdir").symlink_to(outside)
    (workspace / "linkfile.txt").symlink_to(outside / "secret.txt")
    assert fs_tool.list_dir() == []
    assert fs_tool.search("SECRET") == "No matches found"


def test_symlinks_inside_the_workspace_are_kept(
    workspace: Path, fs_tool: FilesystemTool
) -> None:
    (workspace / "real").mkdir()
    (workspace / "real" / "a.txt").write_text("TARGET", encoding="utf-8")
    (workspace / "alias").symlink_to(workspace / "real")
    (workspace / "link.txt").symlink_to(workspace / "real" / "a.txt")
    assert "alias/a.txt" in fs_tool.list_dir()
    assert "link.txt:1: TARGET" in fs_tool.search("TARGET")


@pytest.fixture()
def ten_lines(workspace: Path) -> Path:
    path = workspace / "ten.txt"
    path.write_text("".join(f"line {i}\n" for i in range(10)), encoding="utf-8")
    return path


def test_read_file_without_range_returns_the_whole_file(
    ten_lines: Path, fs_tool: FilesystemTool
) -> None:
    assert fs_tool.read_file("ten.txt") == ten_lines.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("offset", "limit", "expected"),
    [
        (4, 2, "line 3\nline 4\n"),
        (9, None, "line 8\nline 9\n"),
        (1, 1, "line 0\n"),
        (10, 1000, "line 9\n"),
    ],
)
def test_read_file_with_a_range_returns_those_lines(
    ten_lines: Path,
    fs_tool: FilesystemTool,
    offset: int,
    limit: int | None,
    expected: str,
) -> None:
    assert fs_tool.read_file("ten.txt", offset=offset, limit=limit) == expected


def test_read_file_offset_is_the_line_number_search_reports(
    ten_lines: Path, fs_tool: FilesystemTool
) -> None:
    hit = fs_tool.search("line 3")
    assert hit == "ten.txt:4: line 3"
    lineno = int(hit.split(":")[1])
    assert fs_tool.read_file("ten.txt", offset=lineno, limit=1) == "line 3\n"


@pytest.mark.parametrize(
    ("offset", "limit", "match"),
    [(0, None, "offset"), (1, 0, "limit"), (11, None, "past the end")],
)
def test_read_file_rejects_a_bad_range(
    ten_lines: Path,
    fs_tool: FilesystemTool,
    offset: int,
    limit: int | None,
    match: str,
) -> None:
    with pytest.raises(ToolError, match=match):
        fs_tool.read_file("ten.txt", offset=offset, limit=limit)


def test_edit_file_replaces_the_one_occurrence(
    workspace: Path, fs_tool: FilesystemTool
) -> None:
    (workspace / "calc.py").write_text(
        "def add(a, b):\n    return a - b\n", encoding="utf-8"
    )
    assert fs_tool.edit_file("calc.py", "a - b", "a + b") == (
        "Replaced 1 occurrence in calc.py"
    )
    assert (workspace / "calc.py").read_text(encoding="utf-8") == (
        "def add(a, b):\n    return a + b\n"
    )


def test_edit_file_refuses_an_ambiguous_edit_unless_replace_all(
    workspace: Path, fs_tool: FilesystemTool
) -> None:
    (workspace / "x.txt").write_text("a\na\n", encoding="utf-8")
    with pytest.raises(ToolError, match="2 times"):
        fs_tool.edit_file("x.txt", "a", "b")
    assert (workspace / "x.txt").read_text(encoding="utf-8") == "a\na\n"
    assert fs_tool.edit_file("x.txt", "a", "b", replace_all=True) == (
        "Replaced 2 occurrences in x.txt"
    )
    assert (workspace / "x.txt").read_text(encoding="utf-8") == "b\nb\n"


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [("missing", "x", "not found"), ("", "x", "empty"), ("a", "a", "the same")],
)
def test_edit_file_rejects_an_edit_it_cannot_make(
    workspace: Path, fs_tool: FilesystemTool, old: str, new: str, match: str
) -> None:
    (workspace / "x.txt").write_text("a\n", encoding="utf-8")
    with pytest.raises(ToolError, match=match):
        fs_tool.edit_file("x.txt", old, new)
    assert (workspace / "x.txt").read_text(encoding="utf-8") == "a\n"


@pytest.mark.parametrize(
    ("before", "old", "new", "after"),
    [
        pytest.param(b"one\r\ntwo\r\n", "two", "three", b"one\r\nthree\r\n", id="crlf"),
        pytest.param(
            b"one\r\ntwo\r\nthree\r\n",
            "one\ntwo",
            "uno\ndue",
            b"uno\r\ndue\r\nthree\r\n",
            id="crlf-multiline",
        ),
        pytest.param(
            b"a\r\nb\r\nc\nd\n", "a\nb", "x\ny", b"x\r\ny\r\nc\nd\n", id="mixed-crlf"
        ),
        pytest.param(
            b"a\r\nb\r\nc\nd\n", "c\nd", "x\ny", b"a\r\nb\r\nx\ny\n", id="mixed-lf"
        ),
    ],
)
def test_edit_file_keeps_line_endings(
    workspace: Path,
    fs_tool: FilesystemTool,
    before: bytes,
    old: str,
    new: str,
    after: bytes,
) -> None:
    (workspace / "f.txt").write_bytes(before)
    fs_tool.edit_file("f.txt", old, new)
    assert (workspace / "f.txt").read_bytes() == after


async def test_edits_of_one_step_to_the_same_file_are_all_kept(
    workspace: Path, fs_tool: FilesystemTool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Slow each edit between reading and writing, so both read before either writes.
    read = FilesystemTool._read

    def slow_read(self, path, **kwargs):
        text = read(self, path, **kwargs)
        time.sleep(0.05)
        return text

    monkeypatch.setattr(FilesystemTool, "_read", slow_read)
    (workspace / "config.txt").write_text("a=1\nb=1\n", encoding="utf-8")
    await asyncio.gather(
        asyncio.to_thread(fs_tool.edit_file, "config.txt", "a=1", "a=2"),
        asyncio.to_thread(fs_tool.edit_file, "config.txt", "b=1", "b=2"),
    )
    assert (workspace / "config.txt").read_text(encoding="utf-8") == "a=2\nb=2\n"


def test_edit_file_keeps_bytes_that_are_not_utf8(
    workspace: Path, fs_tool: FilesystemTool
) -> None:
    (workspace / "latin.txt").write_bytes(b"caf\xe9 x=1")
    assert fs_tool.read_file("latin.txt") == "caf\ufffd x=1"
    fs_tool.edit_file("latin.txt", "x=1", "x=2")
    assert (workspace / "latin.txt").read_bytes() == b"caf\xe9 x=2"


def test_long_results_are_cut_with_a_note(workspace: Path) -> None:
    (workspace / "big.txt").write_text("HIT\n" * 100, encoding="utf-8")
    for name in "abcdefghij":
        (workspace / f"{name}.txt").touch()
    fs = FilesystemTool(workspace_root=str(workspace), max_output_chars=20)

    def shown(name: str, args: dict, output: object) -> object:
        return fs.process_output(output, name, args)

    whole = shown("read_file", {"path": "big.txt"}, fs.read_file("big.txt"))
    assert whole == (
        "HIT\n" * 5
        + "\n[… 380 characters left out: pass `offset` and `limit` to read the rest …]"
    )
    part = shown("read_file", {"limit": 50}, fs.read_file("big.txt", limit=50))
    assert part.endswith(": pass a smaller `limit` …]")
    assert shown("search", {}, fs.search("HIT")).endswith(
        ": narrow the `path` or the pattern …]"
    )
    assert shown("list_dir", {}, fs.list_dir()) == [
        "a.txt",
        "b.txt",
        "big.txt",
        "[… 8 more entries: pass a smaller `depth` or a subdirectory …]",
    ]


def test_the_workspace_is_the_current_directory_by_default(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(workspace)
    (workspace / "here.txt").write_text("here", encoding="utf-8")
    assert FilesystemTool().read_file("here.txt") == "here"
