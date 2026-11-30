from __future__ import annotations

from pathlib import Path

import pytest

from ant_ai.workflow.visualize import render_workflow
from tests.workflow_fixtures import conditional_workflow, linear_workflow

pytest.importorskip("graphviz", reason="graphviz package not installed")
pytestmark = pytest.mark.graphviz


@pytest.mark.parametrize(
    ("fmt", "suffix", "magic"),
    [
        ("png", ".png", b"\x89PNG"),
        ("jpg", ".jpeg", b"\xff\xd8\xff"),
        ("pdf", ".pdf", b"%PDF"),
        ("svg", ".svg", b"<?xml"),
    ],
    ids=["png", "jpg", "pdf", "svg"],
)
def test_render_writes_the_format_replacing_the_extension(
    fmt: str, suffix: str, magic: bytes, tmp_path: Path
):
    out = render_workflow(
        linear_workflow(), tmp_path / "wf.txt", format=fmt, rankdir="TB"
    )

    assert out == tmp_path / f"wf{suffix}"
    assert out.read_bytes().startswith(magic)


def test_svg_shows_every_node_and_the_router(tmp_path: Path):
    svg = render_workflow(
        conditional_workflow(), tmp_path / "wf", format="svg"
    ).read_text()

    for label in ("START", "END", "A", "B", "my_router"):
        assert f">{label}</text>" in svg


def test_latex_is_a_standalone_tikz_document(tmp_path: Path):
    tex = render_workflow(
        linear_workflow(), tmp_path / "wf", format="latex"
    ).read_text()

    assert tex.startswith("\\documentclass{standalone}\n\\usepackage{tikz}")
    assert tex.endswith("\\end{tikzpicture}\n\\end{document}")
    assert "\\draw[->, >=Stealth] (START) -- (A);" in tex
    assert "\\draw[->, >=Stealth] (A) -- (END);" in tex
    assert "ellipse, fill=blue!10" in tex
    assert "rectangle, rounded corners=3pt, fill=white" in tex


def test_latex_draws_the_router_as_a_diamond_with_dashed_edges(tmp_path: Path):
    tex = render_workflow(
        conditional_workflow(), tmp_path / "wf", format="latex"
    ).read_text()

    assert "diamond, aspect=2, fill=yellow!30" in tex
    assert "{my\\_router};" in tex
    assert "\\draw[->, dashed, >=Stealth] (__router_A__) -- (B);" in tex
    assert "\\draw[->, dashed, >=Stealth] (__router_A__) -- (END);" in tex
