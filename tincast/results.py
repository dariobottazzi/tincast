"""Result containers shared by the simulator and the inference engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np


def _number(value: float, precision: Optional[int]) -> float:
    """Return ``value`` as a plain float, rounded to ``precision`` decimals if given."""
    return float(value) if precision is None else round(float(value), precision)


def _numbers(values: np.ndarray, precision: Optional[int]) -> list:
    return [_number(v, precision) for v in values]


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

    kind: ClassVar[str] = "trajectory"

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

    def to_dict(self, precision: Optional[int] = None) -> Dict[str, Any]:
        """Return a JSON- and YAML-serialisable dictionary.

        Parameters
        ----------
        precision : int, optional
            Round every probability to this many decimals; ``None`` (default) keeps full precision.

        Returns
        -------
        dict
            ``{"kind": ..., "times": [...], "nodes": [...], "probabilities": {name: [...]}}``
            with plain Python numbers (full precision) and one probability per time step
            for every node. Subclasses add their own keys.

        Examples
        --------
        >>> import numpy as np
        >>> tr = Trajectory(np.arange(2), ("a",), np.array([[0.1], [0.30000000000000004]]))
        >>> tr.to_dict()["probabilities"], tr.to_dict(precision=6)["probabilities"]
        ({'a': [0.1, 0.30000000000000004]}, {'a': [0.1, 0.3]})
        """
        return {
            "kind": self.kind,
            "times": [int(t) for t in self.times],
            "nodes": list(self.names),
            "probabilities": {n: _numbers(self[n], precision) for n in self.names},
        }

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

    kind: ClassVar[str] = "simulation"

    def to_dict(self, precision: Optional[int] = None) -> Dict[str, Any]:
        """See :meth:`Trajectory.to_dict`; adds ``"initial"``, the steady state before ``t = 0``."""
        data = super().to_dict(precision)
        data["initial"] = {n: _number(v, precision) for n, v in self.initial.items()}
        return data


@dataclass
class Posterior(Trajectory):
    """Exact-inference output.

    Parameters
    ----------
    evidence_likelihood : float
        ``P(observations)`` under the model; ``1.0`` when there are none.
    """

    evidence_likelihood: float = 1.0

    kind: ClassVar[str] = "posterior"

    def to_dict(self, precision: Optional[int] = None) -> Dict[str, Any]:
        """See :meth:`Trajectory.to_dict`; adds ``"evidence_likelihood"``."""
        data = super().to_dict(precision)
        data["evidence_likelihood"] = _number(self.evidence_likelihood, precision)
        return data
