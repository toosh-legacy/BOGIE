"""Physics sanity tests for the Bekker-Wong terramechanics module."""

import numpy as np
import pytest

from rover_sim.terramechanics import (
    SOILS,
    Soil,
    bulldozing_resistance_n,
    compaction_resistance_n,
    contact_length_m,
    drawbar_pull_n,
    max_slope_deg,
    max_thrust_n,
    sinkage_m,
    slip_for_drawbar,
    stack_soils,
)

G_MARS = 3.71
NOM = SOILS["mars_regolith_nominal"]


def curiosity_load():
    return 899.0 * G_MARS / 6


def test_soils_complete_and_cited():
    for name in ["mars_regolith_nominal", "mars_drift_sand", "mars_duricrust",
                 "lunar_regolith", "dry_sand", "bedrock"]:
        s = SOILS[name]
        assert isinstance(s, Soil) and s.name == name
        assert s.citation and len(s.citation) > 10
        assert 0 < s.n < 2 and s.k_phi > 0 and 0 < s.friction_deg < 60 and s.shear_k_m > 0


def test_sinkage_monotonic():
    loads = np.array([100.0, 300.0, 600.0])
    z = sinkage_m(loads, 0.5, 0.4, NOM)
    assert np.all(np.diff(z) > 0)
    zw = sinkage_m(500.0, 0.5, np.array([0.1, 0.2, 0.4]), NOM)
    assert np.all(np.diff(zw) < 0)
    zd = sinkage_m(500.0, np.array([0.2, 0.5, 1.0]), 0.3, NOM)
    assert np.all(np.diff(zd) < 0)


def test_soil_ordering_and_bedrock():
    w = curiosity_load()
    assert sinkage_m(w, 0.5, 0.4, SOILS["mars_drift_sand"]) > sinkage_m(w, 0.5, 0.4, SOILS["mars_duricrust"])
    assert sinkage_m(w, 0.5, 0.4, SOILS["bedrock"]) < 1e-3


def test_thrust_increases_with_slip_and_saturates():
    w = curiosity_load()
    z = sinkage_m(w, 0.5, 0.4, NOM)
    L = contact_length_m(0.5, z)
    s = np.linspace(0.0, 1.0, 21)
    h = max_thrust_n(w, L, 0.4, NOM, s)
    assert h[0] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(h) > 0)
    # saturation: increments shrink and stay below the Mohr-Coulomb limit
    assert np.diff(h)[-1] < np.diff(h)[0]
    hmax = 0.4 * L * NOM.cohesion_kpa * 1e3 + w * np.tan(np.radians(NOM.friction_deg))
    assert h[-1] < hmax
    assert max_thrust_n(w, L, 0.4, NOM, 50.0) == pytest.approx(hmax, rel=0.02)


def test_resistances_nonnegative_and_grow_with_load():
    loads = np.array([0.0, 200.0, 600.0])
    rc = compaction_resistance_n(loads, 0.5, 0.4, NOM)
    assert rc[0] == 0 and np.all(np.diff(rc) > 0)
    z = sinkage_m(loads, 0.5, 0.4, NOM)
    rb = bulldozing_resistance_n(z, 0.5, 0.4, NOM, G_MARS)
    assert np.all(rb >= 0)
    # deep sinkage in drift sand does bulldoze
    zd = np.array([0.2])
    assert bulldozing_resistance_n(zd, 0.5, 0.4, SOILS["mars_drift_sand"], G_MARS)[0] > 0


def test_required_slip_increases_with_slope():
    W = 899.0 * G_MARS
    th = np.radians(np.array([0.0, 5.0, 10.0, 15.0]))
    load = W * np.cos(th) / 6
    req = W * np.sin(th) / 6
    slip, stalled = slip_for_drawbar(req, load, 0.5, 0.4, NOM, G_MARS)
    assert not stalled.any()
    assert np.all(np.diff(slip) > 0)
    assert np.all((slip >= 0) & (slip <= 0.95))
    # impossible demand stalls
    s2, st2 = slip_for_drawbar(np.array([1e6]), np.array([load[0]]), 0.5, 0.4, NOM, G_MARS)
    assert st2[0] and s2[0] == 1.0


def test_max_slope_soil_ordering():
    m = 899.0
    drift = max_slope_deg(m, 6, 0.5, 0.4, SOILS["mars_drift_sand"], G_MARS)
    crust = max_slope_deg(m, 6, 0.5, 0.4, SOILS["mars_duricrust"], G_MARS)
    assert drift < crust


def test_curiosity_reference():
    z = sinkage_m(curiosity_load(), 0.5, 0.4, NOM)
    assert 0.005 <= z <= 0.05
    th = max_slope_deg(899.0, 6, 0.5, 0.4, NOM, G_MARS)
    assert 15.0 <= th <= 35.0


def test_sojourner_reference():
    th = max_slope_deg(11.5, 6, 0.13, 0.07, NOM, G_MARS)
    assert 5.0 <= th <= 35.0


def test_vectorized_shapes():
    N, S = 4, 3
    load = np.linspace(100, 600, N)[:, None]
    d = np.full((N, 1), 0.5)
    w = np.full((N, 1), 0.3)
    soils = stack_soils([SOILS["mars_drift_sand"], NOM, SOILS["mars_duricrust"]])
    slip = np.full((N, S), 0.3)
    z = sinkage_m(load, d, w, soils)
    assert z.shape == (N, S)
    assert drawbar_pull_n(load, d, w, soils, slip, G_MARS).shape == (N, S)
    req = np.full((N, S), 20.0)
    s, st = slip_for_drawbar(req, load, d, w, soils, G_MARS)
    assert s.shape == (N, S) and st.shape == (N, S)
    th = max_slope_deg(np.array([899.0, 500.0, 50.0, 11.5])[:, None], 6, d, w, soils, G_MARS)
    assert th.shape == (N, S)
    # drift column worst in every row
    assert np.all(th[:, 0] < th[:, 2])


def test_edge_inputs_no_nan():
    for soil in SOILS.values():
        z = sinkage_m(np.array([0.0, 1.0]), np.array([0.0, 0.5]), np.array([0.0, 0.4]), soil)
        assert np.all(np.isfinite(z))
        dp = drawbar_pull_n(np.array([0.0, 100.0]), np.array([0.0, 0.5]), np.array([0.0, 0.4]),
                            soil, np.array([0.0, 0.0]), G_MARS)
        assert np.all(np.isfinite(dp))
        s, st = slip_for_drawbar(np.array([0.0, 0.0]), np.array([0.0, 100.0]), 0.5, 0.4, soil, G_MARS)
        assert np.all(np.isfinite(s))
        th = max_slope_deg(np.array([0.0, 100.0]), 6, 0.5, 0.4, soil, 1.62)
        assert np.all(np.isfinite(th))
