"""The CAST mechanism of one event node.

:class:`Mechanism` is the single place where a node's incoming arcs are
turned into probabilities. Both the forward simulator and the exact
inference engine use it, so they cannot drift apart.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, Sequence, Tuple

import numpy as np

from .aggregation import Aggregator
from .exceptions import IntractableError
from .model import TIN, Arc


class Mechanism:
    """Conditional probability of a child given its influencing parents.

    Parameters
    ----------
    tin : TIN
        The network.
    child : str
        Name of an event node.
    aggregator : Aggregator
        Rule that combines strengths into a probability.
    max_parents : int, default 16
        Upper bound on the number of influencing parents. The table has
        ``2 ** n`` entries, so exact enumeration is refused above this.

    Attributes
    ----------
    arcs : tuple of Arc
        The non-inert incoming arcs. Axis ``i`` of :meth:`table` corresponds
        to ``arcs[i]``.
    baseline : float
        The child's baseline probability.

    Raises
    ------
    IntractableError
        If there are more than ``max_parents`` influencing arcs.
    """

    def __init__(self, tin: TIN, child: str, aggregator: Aggregator, max_parents: int = 16) -> None:
        node = tin.nodes[child]
        if node.is_action:
            raise ValueError(f"{child!r} is an action node and has no mechanism")
        self._aggregator = aggregator
        self.baseline: float = node.baseline  # type: ignore[attr-defined]
        self.arcs: Tuple[Arc, ...] = tin.influencing(child)
        if len(self.arcs) > max_parents:
            raise IntractableError(
                f"{child!r} has {len(self.arcs)} influencing parents (> max_parents={max_parents}); "
                "exact enumeration needs 2**n table entries"
            )
        self._time_varying = any(a.is_time_varying for a in self.arcs)
        self._cache: Dict[int, np.ndarray] = {}

    @property
    def is_time_varying(self) -> bool:
        """bool: ``True`` if any incoming arc has a non-constant profile."""
        return self._time_varying

    def table(self, t: int) -> np.ndarray:
        """Return ``P(child = True | parent states)`` at time ``t``.

        Parameters
        ----------
        t : int
            Evaluation time (matters only for time-varying arcs).

        Returns
        -------
        numpy.ndarray
            Array of shape ``(2,) * n`` with ``n = len(self.arcs)``. Index ``1``
            on an axis means the corresponding parent is true. With no parents
            the result is a 0-d array holding the baseline.
        """
        key = t if self._time_varying else 0
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        n = len(self.arcs)
        table = np.empty((2,) * n)
        for state in product((0, 1), repeat=n):
            strengths = [a.strength(bool(s), t) for a, s in zip(self.arcs, state)]
            table[state] = self._aggregator(self.baseline, strengths)
        self._cache[key] = table
        return table

    def marginal(self, parent_probs: Sequence[float], t: int) -> float:
        """Return ``P(child = True)`` for independent parents.

        Parameters
        ----------
        parent_probs : sequence of float
            ``P(parent = True)`` for each arc in :attr:`arcs`, in order.
        t : int
            Evaluation time.

        Returns
        -------
        float
            The expectation of :meth:`table` under independent parents
            (Jeffrey's rule).

        Raises
        ------
        ValueError
            If the number of probabilities does not match :attr:`arcs`.

        Notes
        -----
        Exact only if the parents are independent. Parents that share an
        ancestor are correlated; use :class:`tincast.inference.ExactInference`
        for the exact answer.
        """
        if len(parent_probs) != len(self.arcs):
            raise ValueError(f"expected {len(self.arcs)} parent probabilities, got {len(parent_probs)}")
        result = self.table(t)
        for p in reversed(parent_probs):
            result = result[..., 0] * (1.0 - p) + result[..., 1] * p
        return float(np.clip(result, 0.0, 1.0))
