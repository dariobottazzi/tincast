"""Plotting helpers (require matplotlib)."""

from __future__ import annotations

from typing import Optional, Sequence

from .results import Trajectory


def plot_trajectory(
    trajectory: Trajectory,
    path: Optional[str] = None,
    nodes: Optional[Sequence[str]] = None,
    title: str = "Timed influence net",
):
    """Plot probability against time as step curves.

    Parameters
    ----------
    trajectory : Trajectory
        A simulation result or posterior.
    path : str, optional
        If given, the figure is saved there (PNG, PDF, ... by extension).
    nodes : sequence of str, optional
        Nodes to draw; defaults to all.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The figure (closed when ``path`` is given).
    """
    import matplotlib

    if path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in nodes or trajectory.names:
        ax.step(trajectory.times, trajectory[name], where="post", label=name)
    ax.set_xlabel("time step")
    ax.set_ylabel("P(true)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
