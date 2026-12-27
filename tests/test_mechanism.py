import numpy as np
import pytest

from tincast import TIN, CastAggregator, ExponentialDecay
from tincast.exceptions import IntractableError
from tincast.mechanism import Mechanism

agg = CastAggregator()


def make(profile=None):
    tin = TIN()
    tin.add_event("a")
    tin.add_event("b")
    tin.add_event("c", baseline=0.3)
    tin.connect("a", "c", 0.6, 0.0, profile=profile)
    tin.connect("b", "c", -0.4, 0.0)
    return tin


def test_table_matches_aggregator():
    m = Mechanism(make(), "c", agg)
    t = m.table(0)
    assert t.shape == (2, 2)
    assert t[1, 0] == pytest.approx(agg(0.3, [0.6, 0.0]))
    assert t[1, 1] == pytest.approx(agg(0.3, [0.6, -0.4]))


def test_marginal_certain_parents_and_jeffrey():
    m = Mechanism(make(), "c", agg)
    assert m.marginal([1.0, 0.0], 0) == pytest.approx(m.table(0)[1, 0])
    expected = sum(
        (pa if sa else 1 - pa) * (pb if sb else 1 - pb) * m.table(0)[sa, sb]
        for sa in (0, 1)
        for sb in (0, 1)
        for pa, pb in [(0.7, 0.2)]
    )
    assert m.marginal([0.7, 0.2], 0) == pytest.approx(expected)


def test_time_varying_table_changes_and_is_cached():
    m = Mechanism(make(ExponentialDecay(0.5)), "c", agg)
    assert m.is_time_varying
    assert m.table(0)[1, 0] > m.table(4)[1, 0] > 0.3
    assert m.table(4) is m.table(4)


def test_constant_profile_reuses_table():
    m = Mechanism(make(), "c", agg)
    assert not m.is_time_varying and m.table(0) is m.table(9)


def test_guards():
    with pytest.raises(IntractableError):
        Mechanism(make(), "c", agg, max_parents=1)
    with pytest.raises(ValueError):
        Mechanism(make(), "c", agg).marginal([0.5], 0)
    tin = make()
    tin.add_action("x")
    with pytest.raises(ValueError):
        Mechanism(tin, "x", agg)
    assert np.isscalar(Mechanism(make(), "c", agg).marginal([0.5, 0.5], 0))
