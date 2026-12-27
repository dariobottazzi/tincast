"""CAST influence aggregation.

CAST (CAusal STrength) logic turns a baseline probability and a set of signed
causal strengths into a conditional probability. The rule implemented in
:class:`CastAggregator` is the one reported by Chang et al. (1994) [1]_, Rosen and
Smith (1996) [2]_ and Haider and Levis (2008) [3]_.

References
----------
.. [1] Chang et al. (1994). Causal strength (CAST) logic. Original report; cited
       in the BayesFusion GeNIe documentation. Full bibliographic details were
       not verified.
.. [2] Rosen, J. A. and Smith, W. L. (1996). Influence net modeling with causal
       strengths: an evolutionary approach. CCRTS.
.. [3] Haider, S. and Levis, A. H. (2008). Modeling time-varying uncertain
       situations using Dynamic Influence Nets. Int. J. Approx. Reasoning 49(2).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, Sequence

_EPS = 1e-12


class Aggregator(ABC):
    """Strategy that maps a baseline and signed strengths to a probability.

    Subclass this to experiment with alternative aggregation rules. An
    aggregator must be *pure*: the same inputs always give the same output.
    """

    @abstractmethod
    def __call__(self, baseline: float, strengths: Sequence[float]) -> float:
        """Return ``P(child = True)`` for one combination of parent states.

        Parameters
        ----------
        baseline : float
            Baseline probability of the child, in ``[0, 1]``.
        strengths : sequence of float
            Signed causal strengths in ``[-1, 1]``, one per influencing parent,
            already selected for that parent's state (``h`` if the parent is
            true, ``g`` if false).

        Returns
        -------
        float
            Probability in ``[0, 1]``.
        """


class CastAggregator(Aggregator):
    """Standard CAST aggregation.

    Notes
    -----
    With ``PI = 1 - prod(1 - C_i)`` over positive strengths and
    ``NI = 1 - prod(1 - |C_i|)`` over negative strengths, the net influence is

    * ``AI = (PI - NI) / (1 - NI)`` if ``PI >= NI``,
    * ``AI = -(NI - PI) / (1 - PI)`` otherwise,

    and the probability is ``b + (1 - b) * AI`` for ``AI >= 0`` or
    ``b + b * AI`` for ``AI < 0``.

    Examples
    --------
    >>> agg = CastAggregator()
    >>> round(agg(0.8, [0.9]), 4)
    0.98
    >>> round(agg(0.5, [0.9, -0.4, -0.5]), 4)
    0.8333
    >>> agg(0.3, [0.5, -0.5])
    0.3
    """

    @staticmethod
    def net_influence(strengths: Iterable[float]) -> float:
        """Combine signed strengths into one net influence in ``[-1, 1]``.

        Parameters
        ----------
        strengths : iterable of float
            Signed causal strengths. Zeros are neutral.

        Returns
        -------
        float
            Positive when promoting influences dominate, negative when
            inhibiting ones do. Fully saturated opposing influences cancel
            to ``0.0``.
        """
        pos = 1.0
        neg = 1.0
        for c in strengths:
            if c > 0:
                pos *= 1.0 - c
            elif c < 0:
                neg *= 1.0 - abs(c)
        pi, ni = 1.0 - pos, 1.0 - neg
        if pi >= ni:
            if ni >= 1.0 - _EPS:
                return 0.0
            return (pi - ni) / (1.0 - ni)
        return -(ni - pi) / (1.0 - pi)

    def __call__(self, baseline: float, strengths: Sequence[float]) -> float:
        """See the base class."""
        ai = self.net_influence(strengths)
        if ai >= 0:
            return baseline + (1.0 - baseline) * ai
        return baseline + baseline * ai

    def __repr__(self) -> str:
        return "CastAggregator()"
