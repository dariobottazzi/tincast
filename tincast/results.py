"""Result containers shared by the simulator and the inference engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np


@dataclass
class Trajectory:
    """Probability of each node being true over time.

    Parameters
    ----------
    times : numpy.ndarray
        Integer time steps, shape ``(T + 1,)``.
    names : tuple of str
        Node names, one per column.
    values : numpy.ndarray
        Probabilities, shape ``(T + 1, len(names))``.

    Examples
    --------
    >>> import numpy as np
    >>> tr = Trajectory(np.arange(2), ("a",), np.array([[0.1], [0.9]]))
    >>> tr["a"].tolist(), tr.at("a", 1)
    ([0.1, 0.9], 0.9)
    """

    times: np.ndarray
    names: Tuple[str, ...]
    values: np.ndarray

    def __post_init__(self) -> None:
        if self.values.shape != (len(self.times), len(self.names)):
            raise ValueError(
                f"values has shape {self.values.shape}, expected {(len(self.times), len(self.names))}"
            )
        self._col: Dict[str, int] = {n: i for i, n in enumerate(self.names)}

    def __getitem__(self, name: str) -> np.ndarray:
        """Return the probability series of ``name`` (a view, shape ``(T+1,)``)."""
        return self.values[:, self._col[name]]

    def __contains__(self, name: object) -> bool:
        return name in self._col

    def at(self, name: str, t: int) -> float:
        """Return ``P(name is true at time t)``."""
        return float(self.values[t, self._col[name]])

    def as_dict(self) -> Dict[str, np.ndarray]:
        """Return ``{name: series}`` for every node."""
        return {n: self[n] for n in self.names}

    def to_csv(self, precision: int = 6) -> str:
        """Render as CSV text with a ``t`` column followed by one column per node."""
        rows = ["t," + ",".join(self.names)]
        for t, row in zip(self.times, self.values):
            rows.append(f"{int(t)}," + ",".join(f"{v:.{precision}f}" for v in row))
        return "\n".join(rows)


@dataclass
class SimulationResult(Trajectory):
    """Forward-simulation output.

    Parameters
    ----------
    initial : dict
        The steady state before ``t = 0`` (all actions off); this is the value
        a delayed parent contributes until its first effect arrives.
    """

    initial: Dict[str, float] = field(default_factory=dict)


@dataclass
class Posterior(Trajectory):
    """Exact-inference output.

    Parameters
    ----------
    evidence_likelihood : float
        ``P(observations)`` under the model; ``1.0`` when there are none.
    """

    evidence_likelihood: float = 1.0
