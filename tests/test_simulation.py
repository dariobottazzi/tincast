import math

import numpy as np
import pytest

from tincast import (
    TIN,
    CastAggregator,
    CycleError,
    ExponentialDecay,
    IntractableError,
    ModelError,
    Persistence,
    Simulator,
    simulate,
)

agg = CastAggregator()


def chain(delay_ab=2, delay_bc=3):
    tin = TIN()
    tin.add_action("A", [(2, None)])
    tin.add_event("B", 0.2)
    tin.add_event("C", 0.1)
    tin.connect("A", "B", 0.8, 0.0, delay_ab)
    tin.connect("B", "C", 0.5, 0.0, delay_bc)
    return tin


def single(persistence=None, profile=None, start=2):
    tin = TIN()
    tin.add_action("A", [(start, None)])
    tin.add_event("B", 0.2, persistence)
    tin.connect("A", "B", 0.8, 0.0, 0, profile)
    return tin


# ---- delays and initial state ------------------------------------------
def test_delays_shift_effects():
    res = simulate(chain(), 12)
    b_on = 0.2 + 0.8 * 0.8
    assert [res.at("B", t) for t in range(4)] == pytest.approx([0.2] * 4)
    assert res.at("B", 4) == pytest.approx(b_on)
    c_idle = 0.2 * agg(0.1, [0.5]) + 0.8 * agg(0.1, [0.0])
    assert res.initial["C"] == pytest.approx(c_idle)
    assert [res.at("C", t) for t in range(7)] == pytest.approx([c_idle] * 7)
    assert res.at("C", 7) == pytest.approx(b_on * agg(0.1, [0.5]) + (1 - b_on) * agg(0.1, [0.0]))


def test_zero_delay_acts_same_step():
    res = simulate(chain(0, 0), 3)
    assert res.at("B", 1) == pytest.approx(0.2) and res.at("B", 2) == pytest.approx(0.84)
    assert res.at("C", 2) > res.at("C", 1)


def test_action_interval_ends():
    tin = TIN()
    tin.add_action("A", [(1, 3)])
    tin.add_event("B", 0.2)
    tin.connect("A", "B", 0.8)
    res = simulate(tin, 5)
    assert [round(float(v), 3) for v in res["B"]] == [0.2, 0.84, 0.84, 0.2, 0.2, 0.2]


def test_initial_state_steady_and_g_effect():
    tin = TIN()
    tin.add_event("X", 0.5)
    tin.add_event("Y", 0.2)
    tin.connect("X", "Y", 0.6, -0.3, 1)
    res = simulate(tin, 3)
    y0 = 0.5 * agg(0.2, [0.6]) + 0.5 * agg(0.2, [-0.3])
    assert res.initial["Y"] == pytest.approx(y0)
    assert res["Y"] == pytest.approx([y0] * 4)
    off = TIN()
    off.add_action("A", [(5, None)])
    off.add_event("B", 0.5)
    off.connect("A", "B", 0.0, 0.4)
    assert simulate(off, 1).at("B", 0) == pytest.approx(0.7)


def test_example_stays_in_unit_interval(example_tin):
    res = simulate(example_tin, 30)
    assert np.all(res.values >= -1e-12) and np.all(res.values <= 1 + 1e-12)


def test_cycles():
    tin = TIN()
    tin.add_event("A", 0.3)
    tin.add_event("B", 0.3)
    tin.connect("A", "B", 0.5, 0.0, 0)
    tin.connect("B", "A", 0.5, 0.0, 0)
    with pytest.raises(CycleError):
        Simulator(tin)
    ok = TIN()
    ok.add_event("A", 0.3)
    ok.add_event("B", 0.3)
    ok.connect("A", "B", 0.5)
    ok.connect("B", "A", 0.5, 0.0, 1)
    assert simulate(ok, 5).values.shape == (6, 2)


def test_guards():
    with pytest.raises(ValueError):
        simulate(chain(), -1)
    big = TIN()
    big.add_event("c")
    for i in range(3):
        big.add_event(f"p{i}")
        big.connect(f"p{i}", "c", 0.1)
    with pytest.raises(IntractableError):
        Simulator(big, max_parents=2)


# ---- time-varying influence ---------------------------------------------
def test_decay_matches_closed_form():
    res = simulate(single(profile=ExponentialDecay(0.5), start=0), 6)
    for t in range(7):
        assert res.at("B", t) == pytest.approx(0.2 + 0.8 * 0.8 * math.exp(-0.5 * t))


def test_decay_start_delays_fading():
    res = simulate(single(profile=ExponentialDecay(1.0, start=4), start=0), 6)
    assert res.at("B", 3) == pytest.approx(0.84) and res.at("B", 4) == pytest.approx(0.84)
    assert res.at("B", 6) < res.at("B", 5) < 0.84


def test_time_varying_never_exceeds_constant():
    const = simulate(single(), 8)["B"]
    fading = simulate(single(profile=ExponentialDecay(0.3)), 8)["B"]
    assert np.all(fading <= const + 1e-12)


# ---- persistence --------------------------------------------------------
def test_symmetric_persistence_hand_computed():
    res = simulate(single(persistence=0.5), 5)
    assert list(np.round(res["B"], 4)) == [0.2, 0.2, 0.52, 0.68, 0.76, 0.8]


def test_full_persistence_freezes_state():
    res = simulate(single(persistence=1.0), 5)
    assert res["B"] == pytest.approx([0.2] * 6)


def test_persistence_slows_response():
    plain = simulate(single(), 6)["B"]
    inert = simulate(single(persistence=0.7), 6)["B"]
    assert inert[2] < plain[2] and inert[6] < plain[6]


def test_latching_node_never_drops():
    tin = TIN()
    tin.add_action("A", [(1, 3)])
    tin.add_event("B", 0.02, Persistence(on=0.95, off=0.5))
    tin.connect("A", "B", 0.8)
    b = simulate(tin, 12)["B"]
    assert b[1] > b[0] + 0.05  # the action pushes it up ...
    assert b[-1] > b[0] + 0.05  # ... and it stays high long after the action ended


@pytest.mark.parametrize(
    "persistence", [0.6, Persistence(0.9, 0.5), Persistence(1.0, 0.0), Persistence(1.0, 1.0)]
)
def test_system_at_rest_stays_at_rest(persistence):
    tin = TIN()
    tin.add_action("A", [(100, None)])  # never fires inside the horizon
    tin.add_event("B", 0.3, persistence)
    tin.add_event("C", 0.1)
    tin.connect("A", "B", 0.8)
    tin.connect("B", "C", 0.5, 0.0, 2)
    res = simulate(tin, 10)
    assert res.values == pytest.approx(np.tile(res.values[0], (11, 1)), abs=1e-9)


def test_persistence_steady_state_is_fixed_point_of_blend():
    for p in (Persistence(0.9, 0.5), Persistence(0.2, 0.7), Persistence.symmetric(0.4)):
        for fresh in (0.05, 0.3, 0.9):
            x = p.steady_state(fresh)
            assert p.blend(x, fresh) == pytest.approx(x)


def test_persistence_after_action_off_decays_gradually():
    tin = TIN()
    tin.add_action("A", [(0, 3)])
    tin.add_event("B", 0.2, 0.5)
    tin.connect("A", "B", 0.8)
    b = simulate(tin, 8)["B"]
    assert b[3] > b[4] > b[5] > b[8] >= 0.2 - 1e-12


def test_static_root_ignores_persistence():
    tin = TIN()
    tin.add_event("R", 0.3, 0.9)
    assert simulate(tin, 3)["R"] == pytest.approx([0.3] * 4)


def test_node_probability_requires_valid_range():
    with pytest.raises(ModelError):
        TIN().add_event("X", 0.5, 1.5)


# -- documented limit: "an idle system stays idle" holds only for constant profiles ----------
def _idle_net(profile, g=0.0, parent_baseline=0.8):
    """Root event P (resting probability ``parent_baseline``) -> Y, action never fires."""
    tin = TIN()
    tin.add_action("X", [(50, None)])
    tin.add_event("P", parent_baseline)
    tin.add_event("Y", 0.3)
    tin.connect("P", "Y", h=-0.4, g=g, profile=profile)
    return tin


def test_idle_system_stays_idle_with_constant_profile():
    y = simulate(_idle_net(None, g=0.3), 8)["Y"]
    assert y == pytest.approx([y[0]] * 9)


@pytest.mark.parametrize("g", [0.0, 0.3])
def test_idle_system_drifts_with_decaying_profile(g):
    tin = _idle_net(ExponentialDecay(0.3), g=g)
    res = Simulator(tin).run(8)
    assert res["Y"][0] == pytest.approx(res.initial["Y"])  # starts at the t = 0 rest value
    assert abs(res["Y"][8] - res["Y"][0]) > 0.01  # ... and then moves with no action firing
    assert res["Y"][8] == pytest.approx(0.3, abs=0.05)  # relaxing toward the baseline


def test_idle_drift_yaml_example(examples_dir):
    pytest.importorskip("yaml")
    from tincast import load_tin

    tin = load_tin(str(examples_dir / "example_idle_drift.yaml"))
    res = simulate(tin, 12)
    assert res.initial["Outage"] == pytest.approx(0.091, abs=1e-4)
    assert res["Outage"][7] == pytest.approx(0.055, abs=1e-3)
    assert res["Outage"][9] > 0.7  # the action fires at t = 8, delay 1
    spec = tin.to_dict()
    del spec["arcs"][1]["profile"]
    flat = simulate(TIN.from_dict(spec), 7)["Outage"]
    assert flat == pytest.approx([0.091] * 8, abs=1e-4)


# -- examples/example_g_cases.yaml: every use of g (tutorial section "A catalogue of g cases") ---
@pytest.fixture
def g_cases(examples_dir):
    pytest.importorskip("yaml")
    from tincast import load_tin

    return load_tin(str(examples_dir / "example_g_cases.yaml"))


@pytest.mark.parametrize(
    "child, p_given_true, p_given_false, posterior_if_true",
    [
        ("A_h_only", 0.790, 0.300, 0.725),
        ("B_enabler", 0.790, 0.150, 0.840),
        ("C_safeguard", 0.150, 0.580, 0.205),
        ("D_both_promote", 0.790, 0.510, 0.608),
        ("E_both_inhibit", 0.120, 0.210, 0.364),
        ("F_absence_only", 0.300, 0.720, 0.294),
    ],
)
def test_g_catalogue_single_parent_patterns(g_cases, child, p_given_true, p_given_false, posterior_if_true):
    from tincast import ExactInference
    from tincast.mechanism import Mechanism

    table = Mechanism(g_cases, child, agg).table(0)  # axis 0 = P; index 1 means true
    assert table[1] == pytest.approx(p_given_true, abs=1e-3)
    assert table[0] == pytest.approx(p_given_false, abs=1e-3)
    post = ExactInference(g_cases, steps=0).posterior([(child, 0, True)]).at("P", 0)
    assert post == pytest.approx(posterior_if_true, abs=1e-3)


def test_g_catalogue_two_parents_soft_and(g_cases):
    from tincast.mechanism import Mechanism

    soft = Mechanism(g_cases, "Both_needed", agg).table(0)  # axes (X, Y)
    assert soft[1, 1] == pytest.approx(0.972, abs=1e-3)
    assert soft[1, 0] == pytest.approx(0.3, abs=1e-9)  # +0.8 and -0.8 cancel to the baseline
    assert soft[0, 1] == pytest.approx(0.3, abs=1e-9)
    assert soft[0, 0] == pytest.approx(0.012, abs=1e-3)
    either = Mechanism(g_cases, "Either_g0", agg).table(0)
    assert either[1, 0] == pytest.approx(0.86, abs=1e-3)  # one true parent is enough when g = 0
    res = simulate(g_cases, 0)
    assert res["Either_g0"][0] == pytest.approx(0.748, abs=1e-3)
    assert res["Both_needed"][0] == pytest.approx(0.396, abs=1e-3)


def test_g_catalogue_time_cases(g_cases):
    res = simulate(g_cases, 12)
    plain, with_g, sticky = res["Service_plain"], res["Service_g"], res["Service_sticky"]
    # g only changes the resting level; while the action is on (t = 4..8, delay 1) the two agree
    assert plain[0] == pytest.approx(0.3) and with_g[0] == pytest.approx(0.21)
    assert plain[4:9] == pytest.approx(with_g[4:9])
    assert with_g[9] == pytest.approx(0.21)  # returns to the g-shifted rest level, not to 0.3
    assert sticky[4] < sticky[8] < with_g[8]  # persistence: gradual rise ...
    assert sticky[9] > with_g[9]  # ... and slow return
    # same (h, g) as C_safeguard, but fading: flat versus drifting toward the 0.3 baseline
    assert res["C_safeguard"] == pytest.approx([0.365] * 13)
    assert res["G_fading"][0] == pytest.approx(0.365)
    assert res["G_fading"][12] == pytest.approx(0.3, abs=0.005)
