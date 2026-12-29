"""Checks on the simulator itself."""
from __future__ import annotations

import numpy as np
import pytest

from sim import core, protocol, rd


def test_mass_balance_without_proliferation():
    """With both proliferation rates set to zero, S + P + D + X is conserved.

    Cells may commit, differentiate or die, but none appear or disappear.
    """
    k = core.Kinetics(rS=0.0, rP=0.0)
    p = dict(protocol.CENTER)
    t, y = core.simulate(p, k, n_out=200)
    total = y[:4].sum(axis=0)
    assert np.allclose(total, total[0], rtol=0, atol=1e-6), (total.min(), total.max())


def test_proliferation_increases_total():
    p = dict(protocol.CENTER)
    t, y = core.simulate(p, n_out=100)
    assert y[:4].sum(axis=0)[-1] > y[:4].sum(axis=0)[0]


def test_states_stay_non_negative():
    gen = np.random.default_rng(3)
    designs = protocol.sample_designs(25, gen)
    for _, row in designs.iterrows():
        t, y = core.simulate({v: row[v] for v in protocol.NAMES}, n_out=40)
        assert (y >= -1e-9).all()


def test_morphogen_decays_after_the_pulse():
    p = dict(protocol.CENTER)
    p["wnt_on_day"], p["wnt_duration"], p["wnt_dose"] = 2.0, 3.0, 5.0
    t, y = core.simulate(p, n_out=400)
    m = y[4]
    assert m[np.argmin(np.abs(t - 5.0))] > m[-1]
    assert m[np.argmin(np.abs(t - 1.0))] < m[np.argmin(np.abs(t - 5.0))]


def test_simulation_is_deterministic():
    p = dict(protocol.CENTER)
    a = core.quality_score(p)
    b = core.quality_score(dict(p))
    assert a == b


def test_t_eval_matches_requested_points():
    p = dict(protocol.CENTER)
    days = np.array([0.0, 1.5, 4.0, 9.25, 14.0])
    t, y = core.simulate(p, t_eval=days)
    assert np.allclose(t, days)
    assert y.shape == (6, len(days))


def test_correlation_matrix_is_positive_definite():
    c = protocol.correlation_matrix().to_numpy()
    assert np.allclose(np.diag(c), 1.0)
    assert np.linalg.eigvalsh(c).min() > 0


@pytest.mark.parametrize("rpm", [0, 45, 90])
def test_shaking_raises_the_critical_radius(rpm):
    r = rd.critical_radius(0.8, rpm)
    assert 0.0 < r < 1.5


def test_critical_radius_is_monotone_in_shaking():
    radii = [rd.critical_radius(0.8, rpm) for rpm in (0, 45, 90)]
    assert radii[0] < radii[1] < radii[2]


def test_viable_fraction_falls_with_size():
    v = [rd.viable_fraction(r, 0.8, 45) for r in (0.1, 0.3, 0.5)]
    assert v[0] >= v[1] >= v[2]
