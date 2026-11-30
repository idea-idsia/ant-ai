from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Literal

import pytest

from ant_ai.workflow.visualize import (
    build_workflow_graph,
    build_workflow_mermaid,
    render_workflow,
)
from ant_ai.workflow.workflow import START, Workflow
from tests.workflow_fixtures import conditional_workflow, linear_workflow, noop


def test_mermaid_of_a_conditional_workflow():
    assert build_workflow_mermaid(conditional_workflow()) == textwrap.dedent(
        """\
        flowchart LR
            n_START(["START"])
            n_END(["END"])
            n_A["A"]
            n_B["B"]
            n_START --> n_A
            n_B --> n_END
            r_A{"my_router"}
            n_A --> r_A
            r_A -.-> n_B
            r_A -.-> n_END"""
    )


def test_mermaid_direction_and_ids_of_names_with_spaces_and_hyphens():
    wf = Workflow().add_node("my-cool node", noop).add_edge(START, "my-cool node")
    src = build_workflow_mermaid(wf, rankdir="TB")
    assert src.splitlines()[0] == "flowchart TB"
    assert '    n_my_cool_node["my-cool node"]' in src
    assert "    n_START --> n_my_cool_node" in src


def _literals(a, s, c):
    if s:
        return "z_node"
    elif c:
        return "a_node"
    return "z_node"


def _non_literal(a, s, c):
    result = "node_b"
    return result


def _annotated_ternary(a, s, c) -> Literal["node_b", "node_c"]:
    return "node_b" if s else "node_c"


def _annotated_dynamic(a, s, c) -> Literal["node_b", "node_c"]:
    return s.destination


def _without_source():
    ns: dict = {}
    exec("def router(a, s, c):\n    return 'node_b'", ns)
    return ns["router"]


@pytest.mark.parametrize(
    ("router", "destinations"),
    [
        (_literals, ["z_node", "a_node"]),
        (_non_literal, []),
        (_annotated_ternary, ["node_b", "node_c"]),
        (_annotated_dynamic, ["node_b", "node_c"]),
        (_without_source(), []),
    ],
    ids=[
        "literal-returns-deduplicated",
        "non-literal",
        "literal-hint",
        "dynamic",
        "no-source",
    ],
)
def test_router_destinations_are_drawn_as_dashed_edges(router, destinations):
    wf = Workflow().add_node("A", noop).add_edge(START, "A")
    wf.add_conditional_edge("A", router)

    lines = build_workflow_mermaid(wf).splitlines()

    assert [ln.split("-.-> n_")[1] for ln in lines if "-.->" in ln] == destinations


@pytest.mark.graphviz
def test_graphviz_source_of_a_conditional_workflow():
    pytest.importorskip("graphviz")
    lines = build_workflow_graph(
        conditional_workflow(), rankdir="TB"
    ).source.splitlines()

    assert "\tfontname=Helvetica fontsize=12 rankdir=TB" in lines
    assert lines[4:] == [
        '\tSTART [label=START fillcolor="#d0e8ff" shape=ellipse style=filled]',
        '\tEND [label=END fillcolor="#d0e8ff" shape=ellipse style=filled]',
        '\tA [label=A fillcolor="#ffffff" shape=rectangle style="filled,rounded"]',
        '\tB [label=B fillcolor="#ffffff" shape=rectangle style="filled,rounded"]',
        "\tSTART -> A",
        "\tB -> END",
        '\t__router_A__ [label=my_router fillcolor="#fff3cd" shape=diamond style=filled]',
        "\tA -> __router_A__",
        "\t__router_A__ -> B [style=dashed]",
        "\t__router_A__ -> END [style=dashed]",
        "}",
    ]


def test_render_mermaid_writes_an_mmd_file_replacing_the_extension(tmp_path: Path):
    out = render_workflow(linear_workflow(), tmp_path / "wf.txt", format="mermaid")

    assert out == tmp_path / "wf.mmd"
    assert out.read_text() == build_workflow_mermaid(linear_workflow())


def test_render_rejects_an_unknown_format(tmp_path: Path):
    with pytest.raises(ValueError, match="format must be one of"):
        render_workflow(linear_workflow(), tmp_path / "wf", format="bmp")  # type: ignore[arg-type]


def test_ant_ai_imports_and_renders_mermaid_without_graphviz():
    """graphviz is the optional `viz` extra: only graphviz rendering may need it."""
    script = textwrap.dedent(
        """
        import sys
        sys.modules["graphviz"] = None  # make `import graphviz` fail
        import ant_ai
        from ant_ai.workflow import END, START, Workflow
        from ant_ai.workflow.visualize import build_workflow_graph, build_workflow_mermaid

        async def node(agent, state, ctx):
            yield state

        wf = Workflow().add_node("n", node).add_edge(START, "n").add_edge("n", END)
        assert "flowchart" in build_workflow_mermaid(wf)
        try:
            build_workflow_graph(wf)
        except ImportError as exc:
            assert "pip install ant-ai[viz]" in str(exc)
        else:
            raise AssertionError("expected ImportError without graphviz")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
