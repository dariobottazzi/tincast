"""Command-line interface: ``python -m tincast model.json --steps 20``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Optional, Sequence

from .exceptions import TINError
from .inference import ExactInference, Observation
from .io import load_tin
from .results import Trajectory
from .simulation import Simulator


def parse_observation(text: str) -> Observation:
    """Parse ``NODE@T=VALUE`` into an :class:`~tincast.inference.Observation`.

    Parameters
    ----------
    text : str
        For example ``Counter_attack@8=1`` or ``Rain@3=false``.

    Returns
    -------
    Observation

    Raises
    ------
    argparse.ArgumentTypeError
        If the text is malformed.

    Examples
    --------
    >>> parse_observation("B@4=true")
    Observation(node='B', t=4, value=True)
    """
    try:
        head, value = text.rsplit("=", 1)
        node, t = head.rsplit("@", 1)
        parsed = value.strip().lower()
        if parsed not in {"1", "0", "true", "false", "t", "f"}:
            raise ValueError(value)
        return Observation(node, int(t), parsed in {"1", "true", "t"})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"cannot parse observation {text!r}; use NODE@T=1|0") from exc


_JSON_DECIMALS = 12  # hides floating-point noise such as 0.12600000000000003 in JSON and YAML

FORMATS = ("csv", "json", "yaml")
"""Output formats of the command-line tool."""


def infer_format(path: Optional[str]) -> str:
    """Return the output format implied by a file name.

    Parameters
    ----------
    path : str or None
        Output path; ``.json``, ``.yaml`` and ``.yml`` select JSON and YAML.

    Returns
    -------
    str
        ``"json"``, ``"yaml"`` or ``"csv"`` (also for ``None`` and unknown extensions).

    Examples
    --------
    >>> infer_format("out.yml"), infer_format("out.JSON"), infer_format("out.txt"), infer_format(None)
    ('yaml', 'json', 'csv', 'csv')
    """
    if path:
        lowered = path.lower()
        if lowered.endswith(".json"):
            return "json"
        if lowered.endswith((".yaml", ".yml")):
            return "yaml"
    return "csv"


def _compact_json(data: Dict[str, Any]) -> str:
    """Dump ``data`` as JSON with one key (or one dict entry) per line and lists on a single line."""
    lines = ["{"]
    items = list(data.items())
    for i, (key, value) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        label = json.dumps(key)
        if isinstance(value, dict) and value:
            inner = [f"    {json.dumps(k)}: {json.dumps(v)}" for k, v in value.items()]
            lines.append(f"  {label}: {{")
            lines.append(",\n".join(inner))
            lines.append(f"  }}{comma}")
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            inner = [f"    {json.dumps(v)}" for v in value]
            lines.append(f"  {label}: [")
            lines.append(",\n".join(inner))
            lines.append(f"  ]{comma}")
        else:
            lines.append(f"  {label}: {json.dumps(value)}{comma}")
    lines.append("}")
    return "\n".join(lines)


def render(result: Trajectory, fmt: str, observations: Sequence[Observation] = ()) -> str:
    """Render a result as CSV, JSON or YAML text.

    Parameters
    ----------
    result : Trajectory
        A simulation result or a posterior.
    fmt : {"csv", "json", "yaml"}
        Output format. YAML needs the optional ``pyyaml`` package.
    observations : sequence of Observation
        Evidence to record in the JSON or YAML document (ignored for CSV).

    Returns
    -------
    str
        The text, without a trailing newline.

    Raises
    ------
    TINError
        If ``fmt`` is YAML and ``pyyaml`` is not installed.
    ValueError
        If ``fmt`` is not one of :data:`FORMATS`.

    Examples
    --------
    >>> import numpy as np
    >>> from tincast.results import Trajectory
    >>> print(render(Trajectory(np.arange(2), ("a",), np.array([[0.5], [1.0]])), "csv"))
    t,a
    0,0.500000
    1,1.000000
    """
    if fmt == "csv":
        return result.to_csv()
    if fmt not in FORMATS:
        raise ValueError(f"unknown output format {fmt!r}; use one of {FORMATS}")
    data: Dict[str, Any] = result.to_dict(precision=_JSON_DECIMALS)
    if observations:
        data["observations"] = [{"node": o.node, "t": o.t, "value": bool(o.value)} for o in observations]
    if fmt == "json":
        return _compact_json(data)
    try:
        import yaml  # optional dependency
    except ImportError as exc:
        raise TINError("YAML output needs the optional dependency pyyaml: pip install pyyaml") from exc
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=10**6).rstrip("\n")


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    ap = argparse.ArgumentParser(prog="tincast", description="Evaluate a timed influence net (CAST logic).")
    ap.add_argument("model", help="JSON or YAML model file")
    ap.add_argument("--steps", type=int, default=20, help="last time step (default 20)")
    ap.add_argument(
        "--observe",
        action="append",
        type=parse_observation,
        default=[],
        metavar="NODE@T=1|0",
        help="hard observation; repeatable. Switches to exact posterior inference",
    )
    ap.add_argument("--nodes", nargs="*", help="restrict output and plot to these nodes")
    ap.add_argument(
        "--format",
        choices=FORMATS,
        help="output format: csv (default), json or yaml (needs pyyaml); json and yaml are structured "
        "documents with the node list, times, probabilities and, for evidence, the observations and "
        "P(observations)",
    )
    ap.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="write the result to this file instead of stdout; without --format the format follows "
        "the extension (.json, .yaml, .yml, otherwise csv)",
    )
    ap.add_argument(
        "--csv", help="write probabilities to this CSV file instead of stdout (same as --format csv -o PATH)"
    )
    ap.add_argument("--plot", help="write a PNG plot to this path")
    ap.add_argument(
        "--mermaid", metavar="PATH", help="write a Mermaid diagram of the structure (.mmd or .md)"
    )
    ap.add_argument("--drawio", metavar="PATH", help="write a draw.io diagram of the structure (.drawio)")
    ap.add_argument(
        "--direction",
        choices=["LR", "TB", "RL", "BT"],
        default="LR",
        help="diagram flow direction (default LR)",
    )
    ap.add_argument("--diagram-only", action="store_true", help="write the diagrams and skip the evaluation")
    ap.add_argument("--max-parents", type=int, default=16, help="exact-enumeration limit per node")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command-line tool.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit status (``0`` on success, ``2`` on a model or evidence error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.csv and args.output:
        parser.error("--csv and --output both name the output file; use only one")
    if args.csv and args.format not in (None, "csv"):
        parser.error("--csv writes CSV; use --output with --format json or yaml")
    out_path = args.csv or args.output
    fmt = "csv" if args.csv else (args.format or infer_format(args.output))
    try:
        tin = load_tin(args.model)
        if args.mermaid or args.drawio:
            from .diagrams import DrawioExporter, MermaidExporter

            if args.mermaid:
                MermaidExporter(direction=args.direction).save(tin, args.mermaid)
            if args.drawio:
                DrawioExporter(direction=args.direction).save(tin, args.drawio)
        if args.diagram_only:
            return 0
        result: Trajectory
        if args.observe:
            posterior = ExactInference(tin, args.steps, max_parents=args.max_parents).posterior(
                args.observe, args.nodes
            )
            if fmt == "csv":  # json/yaml carry the likelihood in the document
                print(f"# P(observations) = {posterior.evidence_likelihood:.6f}", file=sys.stderr)
            result = posterior
        else:
            result = Simulator(tin, max_parents=args.max_parents).run(args.steps)
    except (TINError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        text = render(result, fmt, args.observe)
        if out_path:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        else:
            print(text)
    except (TINError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.plot:
        from .plotting import plot_trajectory

        plot_trajectory(result, args.plot, args.nodes)
    return 0


def _entry() -> None:  # pragma: no cover
    raise SystemExit(main())
