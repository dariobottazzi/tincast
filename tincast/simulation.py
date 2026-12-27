"""Forward evaluation of a TIN: probability of every node over time."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .aggregation import Aggregator, CastAggregator
from .exceptions import ModelError
from .mechanism import Mechanism
from .model import TIN, ActionNode, EventNode
from .results import SimulationResult


class Simulator:
    """Propagate probabilities through a TIN, one time step at a time.

    At each step every event node is computed from its parents' (delayed)
    probabilities with CAST, then blended with its own previous probability
    according to its :class:`~tincast.model.Persistence`.

    Parameters
    ----------
    tin : TIN
        The network. It is validated on construction.
    aggregator : Aggregator, optional
        Aggregation rule; defaults to :class:`~tincast.aggregation.CastAggregator`.
    max_parents : int, default 16
        Largest number of influencing parents per node.

    Notes
    -----
    Parents of a node are treated as independent. This is exact when no two
    parents share a stochastic ancestor, and an approximation otherwise; use
    :class:`~tincast.inference.ExactInference` when that matters. For
    *asymmetric* persistence (``on != off``) a node's own previous state is
    additionally assumed independent of its parents' current effect.

    Time semantics

    * ``t = 0, 1, ..., steps``.
    * A parent reached through an arc with delay ``d`` contributes its value at
      ``t - d``; for ``t - d < 0`` it contributes its *initial* probability,
      the steady state with every action off (persistence included),
      computed with every profile at its ``t = 0`` factor.
    * Action nodes are ``p_on`` while scheduled on and ``p_off`` otherwise.
    * Static root events keep their baseline.

    Examples
    --------
    >>> from tincast import TIN, Simulator
    >>> tin = TIN()
    >>> _ = tin.add_action("a", [(2, None)])
    >>> _ = tin.add_event("b", baseline=0.2)
    >>> _ = tin.connect("a", "b", h=0.8, delay=1)
    >>> res = Simulator(tin).run(steps=4)
    >>> res["b"].round(2).tolist()
    [0.2, 0.2, 0.2, 0.84, 0.84]
    """

    def __init__(
        self,
        tin: TIN,
        aggregator: Optional[Aggregator] = None,
        max_parents: int = 16,
    ) -> None:
        tin.validate()
        self._tin = tin
        self._aggregator = aggregator or CastAggregator()
        self._order = tin.topological_order()
        self._names = tin.names
        self._column = {n: i for i, n in enumerate(self._names)}
        self._mechanisms: Dict[str, Mechanism] = {
            n.name: Mechanism(tin, n.name, self._aggregator, max_parents)
            for n in tin
            if not n.is_action and not tin.is_static_root(n.name)
        }

    @property
    def tin(self) -> TIN:
        """TIN: the network being simulated."""
        return self._tin

    def initial_state(self, max_iter: int = 1000, tol: float = 1e-12) -> Dict[str, float]:
        """Compute the steady state with every action off, ignoring delays.

        Parameters
        ----------
        max_iter : int, default 1000
            Iteration cap for networks with delayed cycles.
        tol : float, default 1e-12
            Convergence threshold on the largest change.

        Returns
        -------
        dict
            ``{name: probability}``. Time-varying arcs are evaluated at ``t = 0``.
            Persistent nodes are at the fixed point of their dynamics.

        Raises
        ------
        ModelError
            If a cyclic network does not converge.

        Notes
        -----
        A system at rest stays at rest only if every profile is constant. With
        a non-constant profile on an arc whose strength is active at rest
        (``g != 0``, or ``h != 0`` from a parent with non-zero resting
        probability) the child keeps changing with ``t`` even though no action
        fires. See ``examples/example_idle_drift.yaml``.
        """
        state: Dict[str, float] = {}
        for node in self._tin:
            if isinstance(node, ActionNode):
                state[node.name] = node.p_off
            elif isinstance(node, EventNode):
                state[node.name] = node.baseline
        for _ in range(max_iter):
            change = 0.0
            for name, mech in self._mechanisms.items():
                new = mech.marginal([state[a.parent] for a in mech.arcs], 0)
                persistence = self._tin.nodes[name].persistence  # type: ignore[attr-defined]
                if not persistence.is_memoryless:
                    new = persistence.steady_state(new, state[name])
                change = max(change, abs(new - state[name]))
                state[name] = new
            if change < tol:
                return state
        raise ModelError("initial state did not converge (cyclic network without a fixed point?)")

    def run(self, steps: int) -> SimulationResult:
        """Evaluate the network for ``t = 0 .. steps``.

        Parameters
        ----------
        steps : int
            Last time step, ``>= 0``.

        Returns
        -------
        SimulationResult
            Probabilities with shape ``(steps + 1, n_nodes)``.

        Raises
        ------
        ValueError
            If ``steps`` is negative.
        """
        if steps < 0:
            raise ValueError("steps must be >= 0")
        init = self.initial_state()
        init_vec = np.array([init[n] for n in self._names])
        values = np.zeros((steps + 1, len(self._names)))
        col = self._column

        for t in range(steps + 1):
            for name in self._order:
                node = self._tin.nodes[name]
                if isinstance(node, ActionNode):
                    values[t, col[name]] = node.probability(t)
                    continue
                assert isinstance(node, EventNode)
                mech = self._mechanisms.get(name)
                if mech is None:  # static root
                    values[t, col[name]] = node.baseline
                    continue
                parent_probs = []
                for arc in mech.arcs:
                    k = t - arc.delay
                    parent_probs.append(values[k, col[arc.parent]] if k >= 0 else init_vec[col[arc.parent]])
                fresh = mech.marginal(parent_probs, t)
                if node.persistence.is_memoryless:
                    p = fresh
                else:
                    prev = values[t - 1, col[name]] if t > 0 else init_vec[col[name]]
                    p = node.persistence.blend(float(prev), fresh)
                values[t, col[name]] = p
        return SimulationResult(np.arange(steps + 1), self._names, values, init)


def simulate(tin: TIN, steps: int, **kwargs) -> SimulationResult:
    """Shortcut for ``Simulator(tin, **kwargs).run(steps)``.

    Parameters
    ----------
    tin : TIN
        The network.
    steps : int
        Last time step.
    **kwargs
        Forwarded to :class:`Simulator`.

    Returns
    -------
    SimulationResult
    """
    return Simulator(tin, **kwargs).run(steps)
