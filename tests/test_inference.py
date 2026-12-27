from itertools import product

import numpy as np
import pytest

from tincast import (
    TIN,
    CastAggregator,
    EvidenceError,
    ExactInference,
    ExponentialDecay,
    ImpossibleEvidenceError,
    Observation,
    Persistence,
    simulate,
)
from tincast.inference import UnrolledNetwork

agg = CastAggregator()


def bayes_chain():
    tin = TIN()
    tin.add_event("R", 0.3)
    tin.add_event("C", 0.3)
    tin.connect("R", "C", 0.6)
    return tin


def test_no_evidence_matches_simulator_when_forward_is_exact(example_tin, dynamic_tin):
    # no persistence, or symmetric persistence, and no correlated parents -> exact
    spec = dynamic_tin.to_dict()
    spec["nodes"][1]["persistence"] = 0.6  # make Morale_high symmetric
    for tin in (example_tin, TIN.from_dict(spec)):
        fwd = simulate(tin, 14)
        post = ExactInference(tin, 14).posterior()
        assert post.values == pytest.approx(fwd.values, abs=1e-9)
        assert post.evidence_likelihood == 1.0


def test_asymmetric_persistence_forward_is_a_close_approximation(dynamic_tin):
    fwd = simulate(dynamic_tin, 14).values
    exact = ExactInference(dynamic_tin, 14).posterior().values
    gap = np.abs(fwd - exact).max()
    assert 1e-6 < gap < 0.05  # documented approximation, not a bug


def test_bayes_rule_hand_computed():
    eng = ExactInference(bayes_chain(), 2)
    post = eng.posterior([("C", 1, True)])
    assert post.evidence_likelihood == pytest.approx(0.426)
    assert post.at("R", 0) == pytest.approx(0.3 * 0.72 / 0.426)
    assert eng.posterior([Observation("C", 1, False)]).at("R", 2) == pytest.approx(0.3 * 0.28 / 0.574)


def test_matches_brute_force_enumeration():
    tin = TIN()
    tin.add_event("R", 0.4)
    tin.add_event("A", 0.2)
    tin.add_event("B", 0.3)
    tin.add_event("Z", 0.1)
    tin.connect("R", "A", 0.7, -0.2)
    tin.connect("R", "B", -0.5, 0.3)
    tin.connect("A", "Z", 0.6)
    tin.connect("B", "Z", 0.5, -0.1)
    num = den = 0.0
    for r, a, b, z in product((0, 1), repeat=4):
        pa = agg(0.2, [0.7 if r else -0.2])
        pb = agg(0.3, [-0.5 if r else 0.3])
        pz = agg(0.1, [0.6 if a else 0.0, 0.5 if b else -0.1])
        p = (0.4 if r else 0.6) * (pa if a else 1 - pa) * (pb if b else 1 - pb) * (pz if z else 1 - pz)
        if z:
            den += p
            num += p * r
    post = ExactInference(tin, 1).posterior([("Z", 1, True)], nodes=["R"])
    assert post.at("R", 1) == pytest.approx(num / den)


def test_shared_ancestor_breaks_forward_independence():
    tin = TIN()
    tin.add_event("R", 0.5)
    for n in "ABZ":
        tin.add_event(n, 0.1)
    tin.connect("R", "A", 0.9)
    tin.connect("R", "B", 0.9)
    tin.connect("A", "Z", 0.8)
    tin.connect("B", "Z", 0.8)
    exact = ExactInference(tin, 1).posterior().at("Z", 1)
    assert abs(simulate(tin, 1).at("Z", 1) - exact) > 1e-3


def test_delay_propagates_evidence_along_causal_chain(example_tin):
    base = ExactInference(example_tin, 16).posterior()
    post = ExactInference(example_tin, 16).posterior([("Counter_attack", 8, True)])
    assert post.at("Morale_high", 7) > base.at("Morale_high", 7) + 0.1  # delay 1 upstream
    assert post.at("Morale_high", 8) == pytest.approx(base.at("Morale_high", 8))  # not on the chain
    assert post.at("Objective_secured", 11) > base.at("Objective_secured", 11)  # delay 3 downstream


def test_evidence_errors():
    eng = ExactInference(bayes_chain(), 2)
    with pytest.raises(EvidenceError):
        eng.posterior([("nope", 0, True)])
    with pytest.raises(EvidenceError):
        eng.posterior([("C", 3, True)])
    with pytest.raises(EvidenceError):
        eng.posterior(nodes=["nope"])
    with pytest.raises(ImpossibleEvidenceError):
        eng.posterior([("C", 0, True), ("C", 0, False)])
    det = TIN()
    det.add_event("R", 0.3)
    det.add_event("C", 0.3)
    det.connect("R", "C", 1.0, -1.0)
    with pytest.raises(ImpossibleEvidenceError):
        ExactInference(det, 1).posterior([("C", 0, True), ("R", 0, False)])


# ---- time-varying and persistence ---------------------------------------
def persistent_chain(rho):
    tin = TIN()
    tin.add_action("A", [(2, 6)])
    tin.add_event("B", 0.2, rho)
    tin.connect("A", "B", 0.8, 0.0, 1, ExponentialDecay(0.2))
    return tin


@pytest.mark.parametrize("rho", [0.0, 0.5, Persistence(0.9, 0.3), Persistence(1.0, 0.0)])
def test_exact_matches_forward_with_persistence_and_decay(rho):
    tin = persistent_chain(rho)
    assert ExactInference(tin, 10).posterior().values == pytest.approx(simulate(tin, 10).values, abs=1e-9)


def test_persistence_carries_evidence_across_time():
    plain = ExactInference(persistent_chain(0.0), 8).posterior([("B", 5, True)])
    sticky = ExactInference(persistent_chain(0.8), 8).posterior([("B", 5, True)])
    base = ExactInference(persistent_chain(0.8), 8).posterior()
    # memoryless: other slices of B are unaffected by an observation at t=5
    assert plain.at("B", 4) == pytest.approx(ExactInference(persistent_chain(0.0), 8).posterior().at("B", 4))
    # persistent: the neighbouring slices both move
    assert sticky.at("B", 4) > base.at("B", 4) + 1e-3
    assert sticky.at("B", 6) > base.at("B", 6) + 1e-3
    assert sticky.at("B", 7) > base.at("B", 7)  # influence fades with distance
    assert sticky.at("B", 7) - base.at("B", 7) < sticky.at("B", 6) - base.at("B", 6)


def test_self_loop_with_persistence_collapses_duplicate_axes():
    tin = TIN()
    tin.add_event("A", 0.3, 0.5)
    tin.connect("A", "A", 0.5, 0.0, 1)
    net = UnrolledNetwork(tin)
    f = net.factor(("A", 2))
    assert len(set(f.variables)) == len(f.variables) == 2  # (A,1) and (A,2)
    assert f.table.sum(axis=-1) == pytest.approx(np.ones((2,)))
    post = ExactInference(tin, 4).posterior([("A", 2, True)])
    assert np.all((post.values >= 0) & (post.values <= 1))
    assert post.at("A", 3) > ExactInference(tin, 4).posterior().at("A", 3)


def test_cpt_rows_are_distributions(dynamic_tin):
    net = UnrolledNetwork(dynamic_tin)
    for name in dynamic_tin.names:
        for t in (-1, 0, 3, 7):
            f = net.factor(net.slot(name, t))
            assert f.table.sum(axis=-1) == pytest.approx(np.ones(f.table.shape[:-1]))
