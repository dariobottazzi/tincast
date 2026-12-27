import pytest

from tincast import (
    TIN,
    ActionNode,
    Arc,
    CycleError,
    ExponentialDecay,
    Interval,
    ModelError,
    Persistence,
    load_tin,
)


def two_nodes():
    tin = TIN()
    tin.add_event("A")
    tin.add_event("B")
    return tin


def test_persistence_value_object():
    assert Persistence().is_memoryless
    p = Persistence.symmetric(0.5)
    assert p.is_symmetric and p.blend(0.2, 0.84) == pytest.approx(0.52)
    assert Persistence(1.0, 1.0).blend(0.3, 0.9) == pytest.approx(0.3)  # frozen
    assert Persistence.from_obj(0.4) == Persistence(0.4, 0.4)
    assert Persistence.from_obj({"on": 0.7}) == Persistence(0.7, 0.0)
    with pytest.raises(ModelError):
        Persistence(1.2, 0.0)


def test_interval():
    iv = Interval(2, 5)
    assert iv.contains(2) and iv.contains(4) and not iv.contains(5) and not iv.contains(1)
    with pytest.raises(ModelError):
        Interval(3, 3)
    with pytest.raises(ModelError):
        Interval(-1)


def test_action_probability():
    a = ActionNode("x", (Interval(1, 3),), p_on=0.9, p_off=0.1)
    assert [a.probability(t) for t in range(5)] == [0.1, 0.9, 0.9, 0.1, 0.1]


@pytest.mark.parametrize("h", [1.01, -1.5, float("nan")])
def test_strength_range(h):
    with pytest.raises(ModelError):
        two_nodes().connect("A", "B", h)


def test_arc_validation_and_strength():
    with pytest.raises(ModelError):
        Arc("A", "B", 0.5, delay=-1)
    with pytest.raises(ModelError):
        Arc("A", "B", 0.5, delay=1.5)
    arc = Arc("A", "B", 0.8, -0.2, 1, ExponentialDecay(0.0))
    assert arc.strength(True, 3) == 0.8 and arc.strength(False, 3) == -0.2
    assert Arc("A", "B", 0.0, 0.0).is_inert


def test_structure_errors():
    tin = two_nodes()
    tin.connect("A", "B", 0.5)
    with pytest.raises(ModelError):
        tin.connect("A", "B", 0.5)  # duplicate arc
    with pytest.raises(ModelError):
        tin.add_event("A")  # duplicate node
    with pytest.raises(ModelError):
        tin.connect("A", "nope", 0.5)
    tin.add_action("X")
    with pytest.raises(ModelError):
        tin.connect("A", "X", 0.5)


def test_zero_delay_cycle_detected_delayed_cycle_ok():
    tin = two_nodes()
    tin.connect("A", "B", 0.5)
    tin.connect("B", "A", 0.5)
    with pytest.raises(CycleError):
        tin.validate()
    tin2 = two_nodes()
    tin2.connect("A", "B", 0.5)
    tin2.connect("B", "A", 0.5, delay=1)
    tin2.validate()


def test_static_root_and_views():
    tin = two_nodes()
    tin.connect("A", "B", 0.0)  # inert arc
    assert tin.is_static_root("A") and tin.is_static_root("B")
    assert tin.names == ("A", "B") and len(tin) == 2 and "A" in tin
    with pytest.raises(TypeError):
        tin.nodes["C"] = None  # read-only view


def test_dict_and_file_roundtrip(dynamic_tin, tmp_path):
    again = TIN.from_dict(dynamic_tin.to_dict())
    assert again.to_dict() == dynamic_tin.to_dict()
    for ext in ("json", "yaml"):
        path = str(tmp_path / f"m.{ext}")
        dynamic_tin.save(path)
        assert load_tin(path).to_dict() == dynamic_tin.to_dict()


def test_missing_key_reported():
    with pytest.raises(ModelError):
        TIN.from_dict({"arcs": [{"parent": "A", "child": "B"}]})
