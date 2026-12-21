"""JAX physics port: parity with NumPy, autodiff vs finite differences, vmap vs loop."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.experiment import experiment_catalog  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.sim import jax_physics as J  # noqa: E402
from rover_sim.sim import physics as P  # noqa: E402
from rover_sim.sim.terrain import generate_terrain  # noqa: E402

RTOL = 1e-6


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


def _setup(cat, mission_id, seed=0):
    m = load_mission(mission_id)
    t = generate_terrain(m.terrain, seed)
    p = P.design_params([from_rover(cat, r) for r in cat.rovers], cat, m)
    return m, t, p, J.to_jax(p), J.terrain_arrays(m, t), J.mission_static(m)


@pytest.mark.parametrize("mission_id", ["mars_rocky_v1", "mars_jezero_delta_v1"])
def test_drive_parity(cat, mission_id):
    m, t, p, jp, route, ms = _setup(cat, mission_id)
    if mission_id == "mars_jezero_delta_v1":
        assert t.soft is not None and t.soft.any()
    ref = P.drive_segments(p, t.slope_deg, t.slip, m, t.soft)
    v, power, slip, stall, reason = (np.asarray(a) for a in J.drive_segments(jp, route, ms))
    np.testing.assert_array_equal(stall, ref.stall)
    codes = np.select([ref.stall_reason == "torque", ref.stall_reason == "traction"], [2, 1], 0)
    np.testing.assert_array_equal(reason, codes)
    np.testing.assert_allclose(v, ref.v_mps, rtol=RTOL, atol=1e-12)
    np.testing.assert_allclose(power, ref.power_w, rtol=RTOL, atol=1e-9)
    np.testing.assert_allclose(slip, ref.slip, rtol=RTOL, atol=1e-9)
    tot = J.traverse_totals(jp, route, ms)
    nref = J.numpy_traverse_totals(p, m, t)
    for k in ("drive_time_h", "drive_energy_wh"):
        np.testing.assert_allclose(np.asarray(tot[k]), nref[k], rtol=RTOL)


def test_solar_and_tip_parity(cat):
    m, t, p, jp, route, ms = _setup(cat, "mars_rocky_v1")
    th = np.linspace(0, 80, 97)
    ref = np.stack([P.solar_cumulative_wh(p.take([i]), m, th) for i in range(p.n)])
    np.testing.assert_allclose(np.asarray(J.solar_cumulative_wh(jp, ms, th)), ref, rtol=RTOL, atol=1e-9)
    rock = t.max_rock_per_segment()
    np.testing.assert_allclose(
        np.asarray(J.tip_margin_deg(jp, t.side_slope_deg, t.slope_deg, rock)),
        P.tip_margin_deg(p, t.side_slope_deg, t.slope_deg, rock),
        rtol=RTOL,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        np.asarray(J.tip_margin_deg(jp, t.side_slope_deg, t.slope_deg)),
        P.tip_margin_deg(p, t.side_slope_deg, t.slope_deg),
        rtol=RTOL,
        atol=1e-9,
    )


def test_with_design_reproduces_params(cat):
    _, _, _, jp, _, _ = _setup(cat, "mars_rocky_v1")
    q = J.with_design(jp)
    for k in ("wheel_r", "crr"):
        np.testing.assert_allclose(np.asarray(q[k]), np.asarray(jp[k]), rtol=1e-12)


@pytest.mark.parametrize("mission_id", ["mars_rocky_v1", "mars_jezero_delta_v1"])
def test_grad_matches_finite_difference(cat, mission_id):
    _, _, _, jp, route, ms = _setup(cat, mission_id)
    p0 = J.take(jp, list(cat.rovers).index("perseverance"))
    x0 = jnp.array([p0["wheel_d"], p0["wheel_w"], p0["speed_frac"]])

    def energy(x):
        q = J.with_design(p0, wheel_d=x[0], wheel_w=x[1], speed_frac=x[2])
        return J.traverse_one(q, route, ms)["drive_energy_wh"]

    assert int(J.traverse_one(p0, route, ms)["n_stall"]) == 0
    g = np.asarray(jax.jit(jax.grad(energy))(x0))
    assert np.all(np.isfinite(g))
    f = jax.jit(energy)
    for i in range(3):
        h = 1e-6 * float(x0[i])
        e = jnp.zeros(3).at[i].set(h)
        fd = (float(f(x0 + e)) - float(f(x0 - e))) / (2 * h)
        assert abs(g[i] - fd) <= 1e-3 * max(abs(fd), 1e-6 * abs(float(f(x0)))), (i, g[i], fd)


def test_vmap_matches_loop(cat):
    _, _, _, jp, route, ms = _setup(cat, "mars_rocky_v1")
    rng = np.random.default_rng(0)
    n = 1000
    idx = rng.integers(0, len(cat.rovers), n)
    big = jax.tree_util.tree_map(lambda a: a[idx], jp)
    big = J.with_design(
        big,
        wheel_d=big["wheel_d"] * rng.uniform(0.8, 1.2, n),
        wheel_w=big["wheel_w"] * rng.uniform(0.8, 1.2, n),
        speed_frac=jnp.asarray(rng.uniform(0.3, 1.0, n)),
    )
    batched = J.traverse_totals(big, route, ms)
    one = jax.jit(J.traverse_one, static_argnums=2)
    loop = np.array([float(one(J.take(big, i), route, ms)["drive_energy_wh"]) for i in range(n)])
    np.testing.assert_allclose(np.asarray(batched["drive_energy_wh"]), loop, rtol=1e-10)
