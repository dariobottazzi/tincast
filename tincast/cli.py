"""Command-line interface: ``python -m tincast model.json --steps 20``."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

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
    ap.add_argument("--csv", help="write probabilities to this CSV file instead of stdout")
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
    args = build_parser().parse_args(argv)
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
            print(f"# P(observations) = {posterior.evidence_likelihood:.6f}", file=sys.stderr)
            result = posterior
        else:
            result = Simulator(tin, max_parents=args.max_parents).run(args.steps)
    except (TINError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    text = result.to_csv()
    if args.csv:
        with open(args.csv, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    if args.plot:
        from .plotting import plot_trajectory

        plot_trajectory(result, args.plot, args.nodes)
    return 0


def _entry() -> None:  # pragma: no cover
    raise SystemExit(main())
