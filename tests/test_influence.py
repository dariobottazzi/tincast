import math

import pytest

from tincast import (
    ConstantProfile,
    CustomProfile,
    ExponentialDecay,
    ModelError,
    PiecewiseConstant,
    SaturatingRise,
)
from tincast.influence import profile_from_dict


def test_zaidi_worked_example():
    p = ExponentialDecay(rate=0.2)
    assert [round(0.99 * p.factor(t), 2) for t in range(3)] == [0.99, 0.81, 0.66]


def test_decay_start_and_constant_flag():
    p = ExponentialDecay(rate=0.5, start=4)
    assert p.factor(2) == 1.0 and p.factor(4) == 1.0
    assert p.factor(6) == pytest.approx(math.exp(-1.0))
    assert ExponentialDecay(rate=0.0).is_constant and not p.is_constant


def test_rise():
    p = SaturatingRise(rate=1.0, start=1)
    assert p.factor(0) == 0.0 and p.factor(1) == 0.0
    assert p.factor(50) == pytest.approx(1.0)


def test_piecewise():
    p = PiecewiseConstant(steps=((2, 0.5), (5, 0.0)), before=1.0)
    assert [p.factor(t) for t in (0, 1, 2, 4, 5, 9)] == [1.0, 1.0, 0.5, 0.5, 0.0, 0.0]


@pytest.mark.parametrize(
    "make",
    [
        lambda: ExponentialDecay(rate=-1),
        lambda: ExponentialDecay(rate=float("nan")),
        lambda: SaturatingRise(rate=0),
        lambda: PiecewiseConstant(steps=((3, 0.5), (3, 0.2))),
        lambda: PiecewiseConstant(steps=((1, 1.5),)),
    ],
)
def test_invalid_parameters(make):
    with pytest.raises(ModelError):
        make()


@pytest.mark.parametrize(
    "profile",
    [
        ConstantProfile(),
        ExponentialDecay(0.3, 2),
        SaturatingRise(0.7, 1),
        PiecewiseConstant(steps=((2, 0.4), (6, 0.9)), before=0.5),
    ],
)
def test_dict_roundtrip(profile):
    again = profile_from_dict(profile.to_dict())
    assert again == profile
    assert [again.factor(t) for t in range(10)] == [profile.factor(t) for t in range(10)]


def test_unknown_type_and_custom_not_serialisable():
    with pytest.raises(ModelError):
        profile_from_dict({"type": "nope"})
    with pytest.raises(ModelError):
        CustomProfile(lambda t: 1.0).to_dict()
