"""Tests for the Mermaid and draw.io exporters."""

import xml.etree.ElementTree as ET

import pytest

from tincast import TIN, ExponentialDecay, ModelError, Persistence
from tincast.diagrams import (
    DrawioExporter,
    MermaidExporter,
    arc_label_parts,
    layered_layout,
    to_drawio,
    to_mermaid,
)


@pytest.fixture
def net():
    tin = TIN()
    tin.add_action("Spike", [(1, 6)])
    tin.add_action("Fix", [(3, None)])
    tin.add_event("Over", baseline=0.1, persistence=Persistence(on=0.5, off=0.2))
    tin.add_event("Out", baseline=0.05)
    tin.connect("Spike", "Over", h=0.7, delay=1)
    tin.connect("Fix", "Over", h=-0.6, g=0.1, delay=2)
    tin.connect("Over", "Out", h=0.8, delay=1, profile=ExponentialDecay(0.2))
    tin.connect("Out", "Over", h=0.0, delay=1)  # inert feedback
    return tin


def test_label_parts():
    tin = TIN()
    tin.add_event("a")
    tin.add_event("b")
    arc = tin.connect("a", "b", h=0.7, g=-0.2, delay=2, profile=ExponentialDecay(0.1))
    assert arc_label_parts(arc) == ["h=+0.7", "g=-0.2", "d=2", "profile=ExponentialDecay"]


def test_layers_follow_longest_path(net):
    lay = layered_layout(net)
    assert lay["Spike"][0] == lay["Fix"][0] == 0
    assert lay["Over"][0] == 1
    assert lay["Out"][0] == 2  # feedback arc Out->Over is ignored


def test_mermaid_structure(net):
    text = to_mermaid(net)
    lines = text.splitlines()
    assert lines[0] == "flowchart LR"
    assert text.count("-->|") == 2  # two positive arcs
    assert text.count("--o|") == 1  # one negative arc
    assert text.count("-.->|") == 1  # one inert arc
    assert "persist on=0.5 off=0.2" in text
    assert "linkStyle 1 stroke:#c62828" in text


def test_mermaid_excludes_inert_and_escapes(net):
    tin = TIN()
    tin.add_event('say "hi"')
    tin.add_event("b")
    tin.connect('say "hi"', "b", h=0.0)
    text = MermaidExporter(include_inert=False).render(tin)
    assert "-.->" not in text
    assert '"hi"' not in text and "#quot;" in text


def test_mermaid_save_markdown(net, tmp_path):
    path = tmp_path / "net.md"
    MermaidExporter().save(net, str(path))
    body = path.read_text(encoding="utf-8")
    assert body.startswith("```mermaid\nflowchart") and body.rstrip().endswith("```")


def test_drawio_is_wellformed_and_consistent(net):
    root = ET.fromstring(to_drawio(net))
    cells = {c.get("id"): c for c in root.iter("mxCell")}
    vertices = [c for c in cells.values() if c.get("vertex")]
    edges = [c for c in cells.values() if c.get("edge")]
    assert len(vertices) == 4 and len(edges) == 4
    for e in edges:
        assert e.get("source") in cells and e.get("target") in cells
    neg = [e for e in edges if "endArrow=oval" in e.get("style")]
    assert len(neg) == 1 and "h=-0.6" in neg[0].get("value")
    # text with markup characters survives a round trip
    assert any("Over" in v.get("value") for v in vertices)


@pytest.mark.parametrize("direction", ["LR", "TB", "RL", "BT"])
def test_drawio_directions_place_layers_monotonically(net, direction):
    root = ET.fromstring(DrawioExporter(direction=direction).render(net))
    geo = {}
    for c in root.iter("mxCell"):
        if c.get("vertex"):
            g = c.find("mxGeometry")
            geo[c.get("value").split("<br>")[0]] = (float(g.get("x")), float(g.get("y")))
    axis = 0 if direction in ("LR", "RL") else 1
    sign = 1 if direction in ("LR", "TB") else -1
    assert sign * geo["Spike"][axis] < sign * geo["Over"][axis] < sign * geo["Out"][axis]


def test_bad_direction():
    with pytest.raises(ModelError):
        MermaidExporter(direction="XY")


def test_empty_network():
    assert to_mermaid(TIN()).startswith("flowchart")
    ET.fromstring(to_drawio(TIN()))
