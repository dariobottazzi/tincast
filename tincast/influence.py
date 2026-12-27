"""Time profiles that modulate the strength of an influence.

A :class:`InfluenceProfile` returns a dimensionless *factor* for each time
step. The strengths ``h`` and ``g`` of an arc are multiplied by this factor
when the child is evaluated, which lets an influence fade, build up or switch
on and off over time.

The exponential decay profile follows the form reported for Timed Influence
Networks by Zaidi, Levis and Papantoni-Kazakos (2009), ``h(t) = h * exp(-lam*t)``.
Their worked example (``lam = 0.2``, ``h = 0.99``) gives ``0.99, 0.81, 0.66``
at ``t = 0, 1, 2``; see :class:`ExponentialDecay`.

.. note::
   The *time origin* and *which time* is passed to the profile (here: the
   evaluation time of the child) are modelling choices of this package.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, Tuple, Type

from .exceptions import ModelError

_REGISTRY: Dict[str, Type[InfluenceProfile]] = {}


def register_profile(cls: Type[InfluenceProfile]) -> Type[InfluenceProfile]:
    """Class decorator that makes a profile loadable from a model file.

    Parameters
    ----------
    cls : type
        An :class:`InfluenceProfile` subclass with a unique ``kind`` string.

    Returns
    -------
    type
        The same class, registered under ``cls.kind``.
    """
    _REGISTRY[cls.kind] = cls
    return cls


def profile_from_dict(spec: Dict[str, Any]) -> InfluenceProfile:
    """Build a profile from its dictionary form.

    Parameters
    ----------
    spec : dict
        Must contain ``"type"``; the remaining keys are constructor arguments.

    Returns
    -------
    InfluenceProfile

    Raises
    ------
    ModelError
        If the type is unknown.

    Examples
    --------
    >>> p = profile_from_dict({"type": "exponential_decay", "rate": 0.2})
    >>> round(p.factor(2), 4)
    0.6703
    """
    params = dict(spec)
    kind = params.pop("type", None)
    if kind not in _REGISTRY:
        raise ModelError(f"unknown influence profile type {kind!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[kind].from_params(**params)


class InfluenceProfile(ABC):
    """Abstract time modulation of an arc's strengths."""

    kind: ClassVar[str]

    @abstractmethod
    def factor(self, t: int) -> float:
        """Return the multiplier applied to ``h`` and ``g`` at time ``t``.

        Parameters
        ----------
        t : int
            Time step of the child being evaluated, ``t >= 0``.

        Returns
        -------
        float
            Multiplier, normally in ``[0, 1]``.
        """

    @property
    def is_constant(self) -> bool:
        """bool: ``True`` if the factor never changes with ``t``."""
        return False

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable description of the profile."""
        raise ModelError(f"{type(self).__name__} cannot be serialised")

    @classmethod
    def from_params(cls, **params: Any) -> InfluenceProfile:
        """Construct the profile from keyword parameters."""
        return cls(**params)  # type: ignore[call-arg]


@register_profile
@dataclass(frozen=True)
class ConstantProfile(InfluenceProfile):
    """No modulation: the factor is always ``1``."""

    kind: ClassVar[str] = "constant"

    def factor(self, t: int) -> float:
        """See the base class."""
        return 1.0

    @property
    def is_constant(self) -> bool:
        """See the base class."""
        return True

    def to_dict(self) -> Dict[str, Any]:
        """See the base class."""
        return {"type": self.kind}


@register_profile
@dataclass(frozen=True)
class ExponentialDecay(InfluenceProfile):
    """Influence that fades as ``exp(-rate * (t - start))``.

    Parameters
    ----------
    rate : float
        Decay rate ``lam >= 0``. Zero means no decay.
    start : int, default 0
        Time at which decay begins. Before ``start`` the factor is ``1``.

    Examples
    --------
    >>> p = ExponentialDecay(rate=0.2)
    >>> [round(0.99 * p.factor(t), 2) for t in range(3)]
    [0.99, 0.81, 0.66]
    >>> ExponentialDecay(rate=1.0, start=5).factor(3)
    1.0
    """

    rate: float
    start: int = 0
    kind: ClassVar[str] = "exponential_decay"

    def __post_init__(self) -> None:
        if not math.isfinite(self.rate) or self.rate < 0:
            raise ModelError(f"decay rate must be finite and >= 0, got {self.rate}")

    def factor(self, t: int) -> float:
        """See the base class."""
        return math.exp(-self.rate * max(0, t - self.start))

    @property
    def is_constant(self) -> bool:
        """See the base class."""
        return self.rate == 0

    def to_dict(self) -> Dict[str, Any]:
        """See the base class."""
        return {"type": self.kind, "rate": self.rate, "start": self.start}


@register_profile
@dataclass(frozen=True)
class SaturatingRise(InfluenceProfile):
    """Influence that builds up as ``1 - exp(-rate * (t - start))``.

    Parameters
    ----------
    rate : float
        Build-up rate, ``> 0``.
    start : int, default 0
        Time at which the influence begins; the factor is ``0`` at and before it.

    Examples
    --------
    >>> SaturatingRise(rate=0.5, start=2).factor(2)
    0.0
    >>> round(SaturatingRise(rate=0.5, start=2).factor(4), 4)
    0.6321
    """

    rate: float
    start: int = 0
    kind: ClassVar[str] = "saturating_rise"

    def __post_init__(self) -> None:
        if not math.isfinite(self.rate) or self.rate <= 0:
            raise ModelError(f"rise rate must be finite and > 0, got {self.rate}")

    def factor(self, t: int) -> float:
        """See the base class."""
        return 1.0 - math.exp(-self.rate * max(0, t - self.start))

    def to_dict(self) -> Dict[str, Any]:
        """See the base class."""
        return {"type": self.kind, "rate": self.rate, "start": self.start}


@register_profile
@dataclass(frozen=True)
class PiecewiseConstant(InfluenceProfile):
    """Step profile: the factor changes at given times.

    Parameters
    ----------
    steps : sequence of (int, float)
        ``(start_time, factor)`` pairs. Each factor applies from its start
        time until the next one. Start times must be strictly increasing.
    before : float, default 1.0
        Factor used before the first start time.

    Examples
    --------
    >>> p = PiecewiseConstant(steps=((3, 0.0), (6, 0.5)))
    >>> [p.factor(t) for t in (0, 3, 5, 6, 9)]
    [1.0, 0.0, 0.0, 0.5, 0.5]
    """

    steps: Tuple[Tuple[int, float], ...]
    before: float = 1.0
    kind: ClassVar[str] = "piecewise"

    def __post_init__(self) -> None:
        steps = tuple((int(s), float(f)) for s, f in self.steps)
        object.__setattr__(self, "steps", steps)
        starts = [s for s, _ in steps]
        if starts != sorted(set(starts)):
            raise ModelError("piecewise start times must be strictly increasing")
        for _, f in steps + ((0, self.before),):
            if not 0.0 <= f <= 1.0:
                raise ModelError(f"piecewise factor {f} outside [0, 1]")

    def factor(self, t: int) -> float:
        """See the base class."""
        value = self.before
        for start, f in self.steps:
            if t >= start:
                value = f
            else:
                break
        return value

    def to_dict(self) -> Dict[str, Any]:
        """See the base class."""
        return {"type": self.kind, "steps": [list(s) for s in self.steps], "before": self.before}


@dataclass(frozen=True)
class CustomProfile(InfluenceProfile):
    """Wrap an arbitrary callable ``t -> factor`` (not serialisable).

    Parameters
    ----------
    func : callable
        Function from an integer time step to a float multiplier. The
        resulting strengths must stay within ``[-1, 1]``.
    """

    func: Callable[[int], float]
    kind: ClassVar[str] = "custom"

    def factor(self, t: int) -> float:
        """See the base class."""
        return float(self.func(t))
