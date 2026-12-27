"""Network definition: nodes, arcs, persistence and the :class:`TIN` container.

A Timed Influence Net (TIN) is a directed graph of binary events. Each arc
carries two CAST strengths (``h`` when the parent is true, ``g`` when it is
false), an integer delay and, optionally, a time profile that modulates the
strengths. Event nodes may be *persistent*: with some probability they keep
their previous state instead of being recomputed from their parents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple, Union

import numpy as np

from .exceptions import CycleError, ModelError
from .influence import ConstantProfile, InfluenceProfile


def _check_probability(value: float, what: str) -> float:
    if not (isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ModelError(f"{what} must be a probability in [0, 1], got {value!r}")
    return float(value)


# --------------------------------------------------------------------------
# Value objects
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Interval:
    """Half-open time interval ``[start, end)``.

    Parameters
    ----------
    start : int
        First time step of the interval, ``>= 0``.
    end : int or None, default None
        First time step *after* the interval. ``None`` means "forever".

    Examples
    --------
    >>> Interval(2, 5).contains(4), Interval(2, 5).contains(5)
    (True, False)
    >>> Interval(2).contains(10**6)
    True
    """

    start: int
    end: Optional[int] = None

    def __post_init__(self) -> None:
        if self.start < 0 or (self.end is not None and self.end <= self.start):
            raise ModelError(f"invalid interval [{self.start}, {self.end})")

    def contains(self, t: int) -> bool:
        """Return ``True`` if time step ``t`` lies inside the interval."""
        return t >= self.start and (self.end is None or t < self.end)


@dataclass(frozen=True)
class Persistence:
    """Inertia of an event's state.

    With persistence, an event at time ``t`` keeps its previous state with a
    probability that depends on that state, and is otherwise recomputed from
    its parents by CAST::

        P(x_t = 1 | x_{t-1} = 1) = on + (1 - on) * f
        P(x_t = 1 | x_{t-1} = 0) = (1 - off) * f

    where ``f`` is the CAST probability given the parents. ``on = off = 0``
    gives the memoryless behaviour of a plain TIN; ``on = off = 1`` freezes
    the node at its initial state.

    Parameters
    ----------
    on : float, default 0.0
        Probability that a true state is retained.
    off : float, default 0.0
        Probability that a false state is retained.

    Notes
    -----
    This is the definition used by this package. The Dynamic Influence Net
    paper (Haider and Levis, 2008) introduces persistence but its exact
    parameterisation was not available when this was written.

    Examples
    --------
    >>> Persistence.symmetric(0.5).blend(prev=0.2, fresh=0.84)
    0.52
    >>> Persistence().is_memoryless
    True
    """

    on: float = 0.0
    off: float = 0.0

    def __post_init__(self) -> None:
        _check_probability(self.on, "persistence 'on'")
        _check_probability(self.off, "persistence 'off'")

    @classmethod
    def symmetric(cls, rho: float) -> Persistence:
        """Return persistence with the same retention ``rho`` for both states."""
        return cls(rho, rho)

    @property
    def is_memoryless(self) -> bool:
        """bool: ``True`` if the node has no inertia."""
        return self.on == 0.0 and self.off == 0.0

    @property
    def is_symmetric(self) -> bool:
        """bool: ``True`` if both states are retained equally."""
        return self.on == self.off

    def blend(self, prev: float, fresh: float) -> float:
        """Marginal ``P(x_t = 1)`` from the previous marginal and the CAST value.

        Parameters
        ----------
        prev : float
            ``P(x_{t-1} = 1)``.
        fresh : float
            Marginal probability that CAST alone would make the node true.

        Returns
        -------
        float
            Exact for symmetric persistence. For asymmetric persistence it
            assumes the previous state and the fresh CAST outcome are
            independent, which is an approximation.
        """
        return prev * self.on + fresh * (prev * (1.0 - self.on) + (1.0 - prev) * (1.0 - self.off))

    def steady_state(self, fresh: Any, current: Any = None) -> Any:
        """Return the fixed point of :meth:`blend` for a constant CAST probability ``fresh``.

        Solves ``p = blend(p, fresh)``, i.e.
        ``p = fresh*(1-off) / ((1-on)*(1-fresh) + fresh*(1-off))``. For symmetric
        persistence this equals ``fresh``.

        Parameters
        ----------
        fresh : float or numpy.ndarray
            CAST probability (marginal, or per parent state).
        current : float or numpy.ndarray, optional
            Value to return where the fixed point is not unique (the node is
            frozen, e.g. ``on = off = 1``). Defaults to ``fresh``.

        Returns
        -------
        float or numpy.ndarray
            The steady-state probability, same shape as ``fresh``.

        Examples
        --------
        >>> Persistence.symmetric(0.6).steady_state(0.3)
        0.3
        >>> round(Persistence(on=0.9, off=0.5).steady_state(0.1), 4)
        0.3571
        """
        f = np.asarray(fresh, dtype=float)
        denom = (1.0 - self.on) * (1.0 - f) + f * (1.0 - self.off)
        ok = denom > 1e-12
        fallback = f if current is None else np.asarray(current, dtype=float)
        out = np.where(ok, f * (1.0 - self.off) / np.where(ok, denom, 1.0), fallback)
        return float(out) if out.ndim == 0 else out

    def to_obj(self) -> Union[float, Dict[str, float]]:
        """Serialise as a number if symmetric, else as ``{"on", "off"}``."""
        return self.on if self.is_symmetric else {"on": self.on, "off": self.off}

    @classmethod
    def from_obj(cls, obj: Union[None, float, Mapping[str, float]]) -> Persistence:
        """Parse a number, a mapping with ``on``/``off`` keys, or ``None``."""
        if obj is None:
            return cls()
        if isinstance(obj, Mapping):
            return cls(obj.get("on", 0.0), obj.get("off", 0.0))
        return cls.symmetric(obj)


NO_PERSISTENCE = Persistence()


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Node:
    """Base class of network nodes.

    Parameters
    ----------
    name : str
        Unique identifier.
    """

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ModelError("node name must be a non-empty string")

    @property
    def is_action(self) -> bool:
        """bool: ``True`` for externally scheduled action nodes."""
        return False


@dataclass(frozen=True)
class EventNode(Node):
    """A binary event whose probability follows from its parents.

    Parameters
    ----------
    name : str
        Unique identifier.
    baseline : float, default 0.5
        Prior probability for a root event; for an event with parents, the
        CAST baseline (probability when isolated from the modelled influences).
    persistence : Persistence, default no persistence
        State inertia; see :class:`Persistence`.
    """

    baseline: float = 0.5
    persistence: Persistence = NO_PERSISTENCE

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_probability(self.baseline, f"baseline of {self.name}")


@dataclass(frozen=True)
class ActionNode(Node):
    """An externally scheduled input (a "course of action" element).

    Parameters
    ----------
    name : str
        Unique identifier.
    schedule : tuple of Interval
        Times at which the action is on.
    p_on : float, default 1.0
        Probability the action is true while scheduled on.
    p_off : float, default 0.0
        Probability the action is true while off, including before ``t = 0``.
    """

    schedule: Tuple[Interval, ...] = (Interval(0),)
    p_on: float = 1.0
    p_off: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_probability(self.p_on, f"p_on of {self.name}")
        _check_probability(self.p_off, f"p_off of {self.name}")

    @property
    def is_action(self) -> bool:
        """See the base class."""
        return True

    def probability(self, t: int) -> float:
        """Return ``P(action true)`` at time ``t``."""
        return self.p_on if any(iv.contains(t) for iv in self.schedule) else self.p_off


# --------------------------------------------------------------------------
# Arcs
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Arc:
    """A directed causal influence ``parent -> child``.

    Parameters
    ----------
    parent, child : str
        Node names.
    h : float
        Causal strength in ``[-1, 1]`` applied when the parent is true.
    g : float, default 0.0
        Causal strength in ``[-1, 1]`` applied when the parent is false.
    delay : int, default 0
        Number of time steps before the parent's state reaches the child.
    profile : InfluenceProfile, default constant
        Time modulation of ``h`` and ``g``; see :mod:`tincast.influence`.

    Notes
    -----
    A strength of ``0`` means "no influence". An arc with ``h == g == 0`` is
    *inert* and is ignored by the evaluators.
    """

    parent: str
    child: str
    h: float
    g: float = 0.0
    delay: int = 0
    profile: InfluenceProfile = field(default_factory=ConstantProfile)

    def __post_init__(self) -> None:
        label = f"{self.parent}->{self.child}"
        for name, v in (("h", self.h), ("g", self.g)):
            if not (isinstance(v, (int, float)) and math.isfinite(v) and -1.0 <= v <= 1.0):
                raise ModelError(f"strength {name}={v!r} on {label} outside [-1, 1]")
        if isinstance(self.delay, bool) or not isinstance(self.delay, int) or self.delay < 0:
            raise ModelError(f"delay on {label} must be an integer >= 0, got {self.delay!r}")

    @property
    def is_inert(self) -> bool:
        """bool: ``True`` if both strengths are zero."""
        return self.h == 0.0 and self.g == 0.0

    @property
    def is_time_varying(self) -> bool:
        """bool: ``True`` if the profile changes the strengths over time."""
        return not self.profile.is_constant

    def strength(self, parent_state: bool, t: int) -> float:
        """Return the effective signed strength at time ``t``.

        Parameters
        ----------
        parent_state : bool
            State of the (delayed) parent.
        t : int
            Evaluation time of the child.

        Returns
        -------
        float
            ``h`` or ``g`` multiplied by the profile factor.

        Raises
        ------
        ModelError
            If a custom profile pushes the strength outside ``[-1, 1]``.
        """
        value = (self.h if parent_state else self.g) * self.profile.factor(t)
        if not -1.0 - 1e-12 <= value <= 1.0 + 1e-12:
            raise ModelError(f"time-varying strength {value} on {self.parent}->{self.child} at t={t}")
        return max(-1.0, min(1.0, value))


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
class TIN:
    """A Timed Influence Net.

    The container owns the nodes and arcs, validates them, and exposes
    read-only views. Evaluation lives elsewhere
    (:class:`tincast.simulation.Simulator`,
    :class:`tincast.inference.ExactInference`).

    Examples
    --------
    >>> tin = TIN()
    >>> _ = tin.add_action("strike", [Interval(1, 4)])
    >>> _ = tin.add_event("effect", baseline=0.2, persistence=0.5)
    >>> _ = tin.connect("strike", "effect", h=0.8, delay=1)
    >>> tin.names
    ('strike', 'effect')
    >>> len(tin.arcs)
    1
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, Node] = {}
        self._arcs: List[Arc] = []
        self._incoming: Dict[str, List[Arc]] = {}

    # -- construction -----------------------------------------------------
    def add_event(
        self,
        name: str,
        baseline: float = 0.5,
        persistence: Union[Persistence, float, None] = None,
    ) -> EventNode:
        """Add an event node.

        Parameters
        ----------
        name : str
            Unique identifier.
        baseline : float, default 0.5
            Baseline probability.
        persistence : Persistence or float or None
            A :class:`Persistence`, a single retention probability applied to
            both states, or ``None`` for no persistence.

        Returns
        -------
        EventNode
            The node that was added.
        """
        if not isinstance(persistence, Persistence):
            persistence = Persistence.from_obj(persistence)
        return self._add(EventNode(name, baseline, persistence))  # type: ignore[return-value]

    def add_action(
        self,
        name: str,
        schedule: Iterable[Union[Interval, Tuple[int, Optional[int]]]] = (Interval(0),),
        p_on: float = 1.0,
        p_off: float = 0.0,
    ) -> ActionNode:
        """Add an action node.

        Parameters
        ----------
        name : str
            Unique identifier.
        schedule : iterable of Interval or (start, end) tuple
            When the action is on. Defaults to "on from t=0 forever".
        p_on, p_off : float
            Probability of being true while on / off.

        Returns
        -------
        ActionNode
            The node that was added.
        """
        intervals = tuple(iv if isinstance(iv, Interval) else Interval(*iv) for iv in schedule)
        return self._add(ActionNode(name, intervals, p_on, p_off))  # type: ignore[return-value]

    def connect(
        self,
        parent: str,
        child: str,
        h: float,
        g: float = 0.0,
        delay: int = 0,
        profile: Optional[InfluenceProfile] = None,
    ) -> Arc:
        """Add an arc ``parent -> child``.

        Parameters
        ----------
        parent, child : str
            Names of existing nodes. Actions cannot be children.
        h, g : float
            Causal strengths for parent true / false.
        delay : int, default 0
            Delay in time steps.
        profile : InfluenceProfile, optional
            Time modulation of the strengths.

        Returns
        -------
        Arc
            The arc that was added.

        Raises
        ------
        ModelError
            For unknown nodes, duplicate arcs or out-of-range values.
        """
        for name in (parent, child):
            if name not in self._nodes:
                raise ModelError(f"unknown node {name!r}")
        if self._nodes[child].is_action:
            raise ModelError(f"action node {child!r} cannot have parents")
        if any(a.parent == parent for a in self._incoming[child]):
            raise ModelError(f"duplicate arc {parent}->{child}")
        arc = Arc(parent, child, h, g, delay, profile or ConstantProfile())
        self._arcs.append(arc)
        self._incoming[child].append(arc)
        return arc

    def _add(self, node: Node) -> Node:
        if node.name in self._nodes:
            raise ModelError(f"duplicate node {node.name!r}")
        self._nodes[node.name] = node
        self._incoming[node.name] = []
        return node

    # -- read access ------------------------------------------------------
    @property
    def nodes(self) -> Mapping[str, Node]:
        """Mapping[str, Node]: read-only view of the nodes, in insertion order."""
        return MappingProxyType(self._nodes)

    @property
    def names(self) -> Tuple[str, ...]:
        """Tuple of str: node names in insertion order."""
        return tuple(self._nodes)

    @property
    def arcs(self) -> Tuple[Arc, ...]:
        """Tuple of Arc: all arcs in insertion order."""
        return tuple(self._arcs)

    def __contains__(self, name: object) -> bool:
        return name in self._nodes

    def __iter__(self) -> Iterator[Node]:
        return iter(self._nodes.values())

    def __len__(self) -> int:
        return len(self._nodes)

    def __repr__(self) -> str:
        return f"TIN(nodes={len(self._nodes)}, arcs={len(self._arcs)})"

    def incoming(self, name: str) -> Tuple[Arc, ...]:
        """Return the arcs that end at ``name``."""
        return tuple(self._incoming[name])

    def influencing(self, name: str) -> Tuple[Arc, ...]:
        """Return the incoming arcs that are not inert."""
        return tuple(a for a in self._incoming[name] if not a.is_inert)

    def is_static_root(self, name: str) -> bool:
        """Return ``True`` for event nodes with no influencing parents.

        Such nodes are time-invariant latent variables: they keep their
        baseline probability and are perfectly correlated across time.
        """
        return not self._nodes[name].is_action and not self.influencing(name)

    # -- structure --------------------------------------------------------
    def topological_order(self) -> Tuple[str, ...]:
        """Return node names ordered so that zero-delay parents come first.

        Raises
        ------
        CycleError
            If arcs with zero delay form a cycle. Cycles that contain at
            least one arc with ``delay >= 1`` are allowed.
        """
        indeg = {n: 0 for n in self._nodes}
        out: Dict[str, List[str]] = {n: [] for n in self._nodes}
        for a in self._arcs:
            if a.delay == 0:
                indeg[a.child] += 1
                out[a.parent].append(a.child)
        ready = [n for n in self._nodes if indeg[n] == 0]
        order: List[str] = []
        while ready:
            n = ready.pop(0)
            order.append(n)
            for c in out[n]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
        if len(order) != len(self._nodes):
            stuck = sorted(set(self._nodes) - set(order))
            raise CycleError(f"zero-delay cycle among nodes: {stuck}")
        return tuple(order)

    def validate(self) -> None:
        """Check global consistency.

        Raises
        ------
        CycleError
            If the zero-delay subgraph is cyclic.
        """
        self.topological_order()

    # -- (de)serialisation ------------------------------------------------
    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> TIN:
        """Build a network from its dictionary form; see :mod:`tincast.io`."""
        from .io import tin_from_dict

        return tin_from_dict(spec)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable dictionary; see :mod:`tincast.io`."""
        from .io import tin_to_dict

        return tin_to_dict(self)

    @classmethod
    def load(cls, path: str) -> TIN:
        """Load a network from a ``.json``, ``.yaml`` or ``.yml`` file."""
        from .io import load_tin

        return load_tin(path)

    def save(self, path: str) -> None:
        """Write the network to a ``.json``, ``.yaml`` or ``.yml`` file."""
        from .io import save_tin

        save_tin(self, path)
