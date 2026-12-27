import itertools
import math
import random

import pytest

from tincast import CastAggregator

agg = CastAggregator()


def test_haider_levis_example():
    assert agg.net_influence([0.9, -0.4, -0.5]) == pytest.approx(2 / 3)
    assert agg(0.5, [0.9, -0.4, -0.5]) == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_dsto_example():
    assert agg.net_influence([0.93, -0.65]) == pytest.approx(0.28 / 0.35)


def test_single_strength_examples():
    assert agg(0.8, [0.9]) == pytest.approx(0.98)
    assert agg(0.5, [-0.4]) == pytest.approx(0.3)


def test_zero_is_neutral():
    assert agg(0.3, [0.0, 0.0]) == pytest.approx(0.3)
    assert agg(0.3, [0.6, 0.0]) == pytest.approx(agg(0.3, [0.6]))


def test_equal_opposites_cancel():
    assert agg(0.3, [0.5, -0.5]) == pytest.approx(0.3)


def test_bounds_and_direction():
    rng = random.Random(1)
    for _ in range(500):
        b = rng.random()
        cs = [rng.uniform(-1, 1) for _ in range(rng.randint(1, 5))]
        p = agg(b, cs)
        assert 0.0 <= p <= 1.0
        if all(c >= 0 for c in cs):
            assert p >= b - 1e-12
        if all(c <= 0 for c in cs):
            assert p <= b + 1e-12


def test_order_invariance():
    cs = [0.7, -0.2, 0.3, -0.6]
    ref = agg(0.4, cs)
    assert all(agg(0.4, p) == pytest.approx(ref) for p in itertools.permutations(cs))


def test_saturation():
    assert math.isfinite(agg(0.4, [1.0, -1.0]))
    assert agg(0.4, [1.0]) == pytest.approx(1.0)
    assert agg(0.4, [-1.0]) == pytest.approx(0.0)
