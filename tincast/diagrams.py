"""Structure diagrams of a network: Mermaid and draw.io (diagrams.net).

Both exporters draw the *structure* of the influence net (nodes, arcs,
strengths, delays); they do not show probabilities over time (see
:mod:`tincast.plotting` for that).

Visual conventions
------------------
* Actions are drawn as stadium (Mermaid) or rounded blue (draw.io) boxes;
  events as rounded boxes (Mermaid) or green ellipses (draw.io).
* A **positive** arc (``h > 0``) ends in an arrowhead and is green; a
  **negative** arc (``h < 0``) ends in a circle and is red. When ``h == 0``
  the sign of ``g`` decides. Inert arcs (``h == g == 0``) are grey and dotted.
* An arc label lists ``h`` always, ``g`` when non-zero, the delay ``d`` when
  positive and the profile name when the influence varies in time.

Examples
--------
>>> from tincast import TIN
>>> tin = TIN()
>>> _ = tin.add_action("A")
>>> _ = tin.add_event("B", baseline=0.2)
>>> _ = tin.connect("A", "B", h=0.7, delay=1)
>>> print(MermaidExporter().render(tin).splitlines()[0])
flowchart LR
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Set, Tuple
from xml.sax.saxutils import escape

from .exceptions import ModelError
from .influence import ConstantProfile
from .model import TIN, ActionNode, Arc, EventNode

_DIRECTIONS = ("LR", "TB", "RL", "BT")
GREEN, RED, GREY = "#2e7d32", "#c62828", "#9e9e9e"


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
def _fmt(x: float) -> str:
    """Format a strength with an explicit sign and no trailing zeros."""
    if x == 0:
        return "0"
    return f"{x:+.2f}".rstrip("0").rstrip(".")


def _prob(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".") or "0"


def arc_sign(arc: Arc) -> int:
    """Return ``+1``, ``-1`` or ``0`` (inert) for the polarity of an arc.

    Parameters
    ----------
    arc : Arc
        The arc to classify.

    Returns
    -------
    int
        Sign of ``h``; if ``h`` is zero, the sign of ``g``.

    Examples
    --------
    >>> arc_sign(Arc("a", "b", h=-0.5))
    -1
    >>> arc_sign(Arc("a", "b", h=0.0, g=0.3))
    1
    >>> arc_sign(Arc("a", "b", h=0.0))
    0
    """
    for v in (arc.h, arc.g):
        if v:
            return 1 if v > 0 else -1
    return 0


def arc_label_parts(arc: Arc) -> List[str]:
    """Return the label fragments of an arc (``h``, ``g``, ``d``, profile).

    Parameters
    ----------
    arc : Arc
        The arc to describe.

    Returns
    -------
    list of str
        For example ``['h=+0.7', 'd=1']``.

    Examples
    --------
    >>> arc_label_parts(Arc("a", "b", h=0.7, g=-0.2, delay=2))
    ['h=+0.7', 'g=-0.2', 'd=2']
    """
    parts = [f"h={_fmt(arc.h)}"]
    if arc.g:
        parts.append(f"g={_fmt(arc.g)}")
    if arc.delay:
        parts.append(f"d={arc.delay}")
    if not isinstance(arc.profile, ConstantProfile):
        parts.append(f"profile={type(arc.profile).__name__}")
    return parts


def node_label_parts(node: object, show_baseline: bool, show_schedule: bool) -> List[str]:
    """Return the label lines of a node (name first).

    Parameters
    ----------
    node : Node
        An :class:`~tincast.model.EventNode` or :class:`~tincast.model.ActionNode`.
    show_baseline : bool
        Add the baseline (and persistence, if any) to event labels.
    show_schedule : bool
        Add the on-intervals to action labels.

    Returns
    -------
    list of str
    """
    if isinstance(node, EventNode):
        lines = [node.name]
        if show_baseline:
            lines.append(f"b={_prob(node.baseline)}")
            p = node.persistence
            if p.on or p.off:
                lines.append(f"persist on={_prob(p.on)} off={_prob(p.off)}")
        return lines
    if isinstance(node, ActionNode):
        lines = [node.name]
        if show_schedule:
            spans = ", ".join(f"{iv.start}-{'inf' if iv.end is None else iv.end}" for iv in node.schedule)
            lines.append(f"on: {spans}")
        return lines
    raise ModelError(f"cannot draw node of type {type(node).__name__}")


def layered_layout(tin: TIN) -> Dict[str, Tuple[int, int]]:
    """Assign each node a ``(layer, position)`` grid cell.

    The layer of a node is its longest distance from a source node along the
    arcs. Arcs that close a cycle (found by depth-first search) are ignored
    when computing layers, so feedback loops do not break the layout.

    Parameters
    ----------
    tin : TIN
        The network.

    Returns
    -------
    dict
        Maps node name to ``(layer, index_within_layer)``.

    Examples
    --------
    >>> from tincast import TIN
    >>> tin = TIN()
    >>> _ = tin.add_action("A")
    >>> _ = tin.add_event("B")
    >>> _ = tin.add_event("C")
    >>> _ = tin.connect("A", "B", h=0.5)
    >>> _ = tin.connect("B", "C", h=0.5)
    >>> layered_layout(tin)
    {'A': (0, 0), 'B': (1, 0), 'C': (2, 0)}
    """
    succ: Dict[str, List[str]] = {n: [] for n in tin.names}
    for a in tin.arcs:
        succ[a.parent].append(a.child)

    back: Set[Tuple[str, str]] = set()
    state: Dict[str, int] = {}

    def dfs(start: str) -> None:
        stack = [(start, iter(succ[start]))]
        state[start] = 1
        while stack:
            node, it = stack[-1]
            for child in it:
                if state.get(child, 0) == 1:
                    back.add((node, child))
                elif state.get(child, 0) == 0:
                    state[child] = 1
                    stack.append((child, iter(succ[child])))
                    break
            else:
                state[node] = 2
                stack.pop()

    for n in tin.names:
        if state.get(n, 0) == 0:
            dfs(n)

    layer = {n: 0 for n in tin.names}
    forward = [(a.parent, a.child) for a in tin.arcs if (a.parent, a.child) not in back]
    for _ in range(len(tin.names)):
        changed = False
        for p, c in forward:
            if layer[c] < layer[p] + 1:
                layer[c] = layer[p] + 1
                changed = True
        if not changed:
            break

    counts: Dict[int, int] = {}
    out: Dict[str, Tuple[int, int]] = {}
    for n in tin.names:
        out[n] = (layer[n], counts.get(layer[n], 0))
        counts[layer[n]] = counts.get(layer[n], 0) + 1
    return out


# --------------------------------------------------------------------------
# Exporters
# --------------------------------------------------------------------------
class DiagramExporter(ABC):
    """Base class of structure-diagram exporters.

    Parameters
    ----------
    direction : {"LR", "TB", "RL", "BT"}, default "LR"
        Flow direction: left-to-right, top-to-bottom, and so on.
    show_baseline : bool, default True
        Print baselines (and persistence) inside event nodes.
    show_schedule : bool, default True
        Print on-intervals inside action nodes.
    include_inert : bool, default True
        Draw arcs with ``h == g == 0`` (grey, dotted).

    Raises
    ------
    ModelError
        If ``direction`` is not one of the four values above.
    """

    #: Default file extension, used by :meth:`save` for documentation only.
    extension = ""

    def __init__(
        self,
        direction: str = "LR",
        show_baseline: bool = True,
        show_schedule: bool = True,
        include_inert: bool = True,
    ) -> None:
        if direction not in _DIRECTIONS:
            raise ModelError(f"direction must be one of {_DIRECTIONS}, got {direction!r}")
        self.direction = direction
        self.show_baseline = show_baseline
        self.show_schedule = show_schedule
        self.include_inert = include_inert

    def _arcs(self, tin: TIN) -> List[Arc]:
        return [a for a in tin.arcs if self.include_inert or not a.is_inert]

    @abstractmethod
    def render(self, tin: TIN) -> str:
        """Return the diagram source for ``tin`` as text."""

    def save(self, tin: TIN, path: str) -> None:
        """Write the diagram to ``path`` (UTF-8).

        Parameters
        ----------
        tin : TIN
            The network to draw.
        path : str
            Destination file.
        """
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.render(tin))


class MermaidExporter(DiagramExporter):
    """Render a network as a Mermaid ``flowchart``.

    Paste the output into any Mermaid renderer (GitHub or GitLab Markdown,
    mermaid.live, ``mmdc``). Saving to a path ending in ``.md`` wraps the
    source in a fenced ``mermaid`` block.

    Parameters
    ----------
    direction, show_baseline, show_schedule, include_inert
        See :class:`DiagramExporter`.

    Examples
    --------
    >>> from tincast import TIN
    >>> tin = TIN()
    >>> _ = tin.add_action("A")
    >>> _ = tin.add_event("B", baseline=0.2)
    >>> _ = tin.connect("A", "B", h=-0.5, delay=1)
    >>> print(MermaidExporter(show_schedule=False).render(tin))
    flowchart LR
        n0(["A"])
        n1("B<br/>b=0.2")
        n0 --o|"h=-0.5, d=1"| n1
        classDef action fill:#dae8fc,stroke:#6c8ebf
        classDef event fill:#d5e8d4,stroke:#82b366
        class n0 action
        class n1 event
        linkStyle 0 stroke:#c62828,stroke-width:2px
    """

    extension = ".mmd"

    @staticmethod
    def _text(lines: List[str]) -> str:
        safe = [s.replace('"', "#quot;") for s in lines]
        return "<br/>".join(safe)

    def render(self, tin: TIN) -> str:
        """Return the Mermaid source.

        Parameters
        ----------
        tin : TIN
            The network to draw.

        Returns
        -------
        str
            Mermaid flowchart source (no trailing newline).
        """
        ids = {name: f"n{i}" for i, name in enumerate(tin.names)}
        out = [f"flowchart {self.direction}"]
        actions, events = [], []
        for name, node in tin.nodes.items():
            text = self._text(node_label_parts(node, self.show_baseline, self.show_schedule))
            if node.is_action:
                out.append(f'    {ids[name]}(["{text}"])')
                actions.append(ids[name])
            else:
                out.append(f'    {ids[name]}("{text}")')
                events.append(ids[name])
        styles: List[str] = []
        for i, arc in enumerate(self._arcs(tin)):
            label = self._text([", ".join(arc_label_parts(arc))])
            sign = arc_sign(arc)
            arrow = {1: "-->", -1: "--o", 0: "-.->"}[sign]
            out.append(f'    {ids[arc.parent]} {arrow}|"{label}"| {ids[arc.child]}')
            colour = {1: GREEN, -1: RED, 0: GREY}[sign]
            if sign:
                styles.append(f"    linkStyle {i} stroke:{colour},stroke-width:2px")
            else:
                styles.append(f"    linkStyle {i} stroke:{colour}")
        out.append("    classDef action fill:#dae8fc,stroke:#6c8ebf")
        out.append("    classDef event fill:#d5e8d4,stroke:#82b366")
        if actions:
            out.append(f"    class {','.join(actions)} action")
        if events:
            out.append(f"    class {','.join(events)} event")
        out.extend(styles)
        return "\n".join(out)

    def save(self, tin: TIN, path: str) -> None:
        """Write the diagram; ``.md`` paths get a fenced ``mermaid`` block.

        Parameters
        ----------
        tin : TIN
            The network to draw.
        path : str
            Destination file (``.mmd``, ``.md`` or anything else).
        """
        text = self.render(tin)
        if path.lower().endswith(".md"):
            text = f"```mermaid\n{text}\n```"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


class DrawioExporter(DiagramExporter):
    """Render a network as an uncompressed draw.io (diagrams.net) file.

    The result opens in diagrams.net or the desktop app (``File > Open``),
    where nodes and arcs are fully editable. Nodes are placed on a layered
    grid (see :func:`layered_layout`) that follows ``direction``.

    Parameters
    ----------
    direction, show_baseline, show_schedule, include_inert
        See :class:`DiagramExporter`.
    node_width, node_height : int, default 140 and 60
        Size of a node in pixels.
    gap_x, gap_y : int, default 120 and 50
        Space between layers (along the flow) and between nodes in a layer.
    """

    extension = ".drawio"

    def __init__(
        self,
        direction: str = "LR",
        show_baseline: bool = True,
        show_schedule: bool = True,
        include_inert: bool = True,
        node_width: int = 140,
        node_height: int = 60,
        gap_x: int = 120,
        gap_y: int = 50,
    ) -> None:
        super().__init__(direction, show_baseline, show_schedule, include_inert)
        self.node_width = node_width
        self.node_height = node_height
        self.gap_x = gap_x
        self.gap_y = gap_y

    @staticmethod
    def _value(lines: List[str]) -> str:
        return escape("<br>".join(escape(s) for s in lines), {'"': "&quot;", "\n": "&#xa;"})

    def _position(
        self, layer: int, index: int, n_layers: int, layer_sizes: Dict[int, int]
    ) -> Tuple[int, int]:
        w, h = self.node_width, self.node_height
        along = (self.gap_x + (w if self.direction in ("LR", "RL") else h)) * layer
        widest = max(layer_sizes.values())
        span = self.gap_y + (h if self.direction in ("LR", "RL") else w)
        across = span * index + span * (widest - layer_sizes[layer]) // 2
        if self.direction in ("RL", "BT"):
            along = (self.gap_x + (w if self.direction == "RL" else h)) * (n_layers - 1 - layer)
        if self.direction in ("LR", "RL"):
            return 40 + along, 40 + across
        return 40 + across, 40 + along

    def render(self, tin: TIN) -> str:
        """Return the draw.io XML document.

        Parameters
        ----------
        tin : TIN
            The network to draw.

        Returns
        -------
        str
            XML text (``<mxfile>`` root, uncompressed).
        """
        layout = layered_layout(tin)
        layer_sizes: Dict[int, int] = {}
        for layer, _ in layout.values():
            layer_sizes[layer] = layer_sizes.get(layer, 0) + 1
        n_layers = max(layer_sizes) + 1 if layer_sizes else 1

        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
        ids = {name: f"n{i}" for i, name in enumerate(tin.names)}
        for name, node in tin.nodes.items():
            layer, index = layout[name]
            x, y = self._position(layer, index, n_layers, layer_sizes)
            if node.is_action:
                style = "rounded=1;arcSize=30;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#6c8ebf;"
            else:
                style = "ellipse;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;"
            value = self._value(node_label_parts(node, self.show_baseline, self.show_schedule))
            cells.append(
                f'<mxCell id="{ids[name]}" value="{value}" style="{style}" vertex="1" parent="1">'
                f'<mxGeometry x="{x}" y="{y}" width="{self.node_width}" height="{self.node_height}" '
                f'as="geometry"/></mxCell>'
            )
        for i, arc in enumerate(self._arcs(tin)):
            sign = arc_sign(arc)
            colour = {1: GREEN, -1: RED, 0: GREY}[sign]
            head = "oval" if sign < 0 else "block"
            dash = "dashed=1;" if sign == 0 else ""
            style = (
                f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=2;{dash}"
                f"strokeColor={colour};fontColor={colour};endArrow={head};endFill={0 if sign < 0 else 1};"
                "labelBackgroundColor=#ffffff;"
            )
            value = self._value([", ".join(arc_label_parts(arc))])
            cells.append(
                f'<mxCell id="e{i}" value="{value}" style="{style}" edge="1" parent="1" '
                f'source="{ids[arc.parent]}" target="{ids[arc.child]}">'
                f'<mxGeometry relative="1" as="geometry"/></mxCell>'
            )
        body = "\n        ".join(cells)
        return (
            '<mxfile host="tincast">\n'
            '  <diagram id="tin" name="Timed influence net">\n'
            '    <mxGraphModel dx="1000" dy="700" grid="1" gridSize="10" guides="1" tooltips="1" '
            'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1169" pageHeight="827" '
            'math="0" shadow="0">\n'
            "      <root>\n"
            f"        {body}\n"
            "      </root>\n"
            "    </mxGraphModel>\n"
            "  </diagram>\n"
            "</mxfile>\n"
        )


def to_mermaid(tin: TIN, **options: object) -> str:
    """Return the Mermaid source of ``tin``.

    Parameters
    ----------
    tin : TIN
        The network to draw.
    **options
        Passed to :class:`MermaidExporter`.

    Returns
    -------
    str
    """
    return MermaidExporter(**options).render(tin)  # type: ignore[arg-type]


def to_drawio(tin: TIN, **options: object) -> str:
    """Return the draw.io XML of ``tin``.

    Parameters
    ----------
    tin : TIN
        The network to draw.
    **options
        Passed to :class:`DrawioExporter`.

    Returns
    -------
    str
    """
    return DrawioExporter(**options).render(tin)  # type: ignore[arg-type]
