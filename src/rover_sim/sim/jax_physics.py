"""JAX port of the per-segment physics in `physics.py` (jit, vmap, grad; CPU or GPU).

Same equations as the NumPy model, written per design and vmapped over designs, so a
batch of N designs x S segments runs as one XLA program on whatever backend JAX has
(`rover_sim.ml.device.jax_backend()`). Covered:

* `drive_segments`   both drive models: "empirical" and "terramechanics" (Bekker-Wong;
                     slip solved by 40-step bisection in `lax.fori_loop`, like NumPy)
* `solar_cumulative_wh`, `tip_margin_deg`
* `traverse_totals`  drive time and drive energy for a route, no failure modelled:
                     stalled segments are skipped and counted, not treated as failures

Precision: importing this module turns on float64 in JAX (`jax_enable_x64`), which the
parity tests need (rtol 1e-6 vs NumPy). That is a process-wide JAX setting. On GPU,
float64 is slow on consumer cards; call `jax.config.update("jax_enable_x64", False)`
after import for float32 throughput if parity is not needed.

Gradients: the bisection result is piecewise constant, so slip is re-attached to the
inputs with an implicit-function step (value unchanged, derivative -dF/dtheta / dF/ds),
which makes `jax.grad` of traverse energy match finite differences.
"""

from __future__ import annotations

import math
from dataclasses import fields
from functools import partial
from typing import NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402

from rover_sim.sim import physics as P  # noqa: E402
from rover_sim.sim import terramechanics as T  # noqa: E402

SOIL_FIELDS = ("n", "k_c", "k_phi", "cohesion_kpa", "friction_deg", "shear_k_m", "density_kg_m3")


class MissionStatic(NamedTuple):
    """The mission scalars the kernels need; hashable so it can be a jit static arg."""

    drive_model: str
    gravity: float
    sol_length_h: float
    daylight_hours: float
    sun_profile: str


def mission_static(mission) -> MissionStatic:
    """The mission fields the JAX kernels treat as compile-time constants."""
    return MissionStatic(
        mission.drive_model,
        float(mission.gravity_mps2),
        float(mission.sol_length_h),
        float(mission.daylight_hours),
        mission.sun_profile,
    )


def to_jax(p: P.Params) -> dict:
    """physics.Params (dataclass of (N,) numpy arrays) -> pytree (dict) of float64 jnp arrays."""
    return {f.name: jnp.asarray(getattr(p, f.name), dtype=jnp.float64) for f in fields(P.Params)}


def with_design(params: dict, wheel_d=None, wheel_w=None, speed_frac=None) -> dict:
    """Replace continuous design variables and recompute what depends on them
    (wheel radius, ground-pressure rolling resistance), as `design_params` would."""
    q = dict(params)
    if wheel_d is not None:
        q["wheel_d"] = wheel_d
    if wheel_w is not None:
        q["wheel_w"] = wheel_w
    if speed_frac is not None:
        q["speed_frac"] = speed_frac
    q["wheel_r"] = q["wheel_d"] / 2
    p_kpa = q["weight_n"] / q["n_wheels"] / (q["wheel_w"] * 0.25 * q["wheel_d"]) / 1000.0
    q["crr"] = P.CRR_BASE + P.CRR_PER_KPA * p_kpa
    return q


def terrain_arrays(mission, terrain) -> dict:
    """Route arrays: slope, soil slip, side slope, max rock, segment length, and per-segment soils."""
    S = len(terrain.slope_deg)
    out = {
        "slope_deg": jnp.asarray(terrain.slope_deg, dtype=jnp.float64),
        "soil_slip": jnp.asarray(terrain.slip, dtype=jnp.float64),
        "side_slope_deg": jnp.asarray(terrain.side_slope_deg, dtype=jnp.float64),
        "rock_m": jnp.asarray(terrain.max_rock_per_segment(), dtype=jnp.float64),
        "segment_m": jnp.full(S, float(terrain.segment_m)),
    }
    soil = P.segment_soils(mission, terrain.soft, S)
    out["soil"] = {k: jnp.asarray(getattr(soil, k), dtype=jnp.float64) for k in SOIL_FIELDS}
    return out


# ----------------------------------------------------------------------------- helpers


def _safe_div(a, b, fill):
    ok = b > 0
    return jnp.where(ok, a / jnp.where(ok, b, 1.0), fill)


def _speed_power(p, f_drive, torque_wheel, stall, slip):
    v_cmd = p["max_speed"] * p["speed_frac"]
    tq_frac = torque_wheel / p["stall_torque"]
    v_torque = p["max_speed"] * jnp.clip((1 - tq_frac) / (1 - P.RATED_LOAD_FRACTION), 0.0, 1.5)
    p_avail = p["n_wheels"] * p["motor_power"] * P.DRIVE_EFFICIENCY
    v_power = _safe_div(p_avail, f_drive, jnp.inf)
    v_wheel = jnp.minimum(jnp.minimum(v_cmd, v_torque), v_power)
    v = jnp.where(stall, 0.0, v_wheel * (1 - slip))
    power = f_drive * v_wheel / P.DRIVE_EFFICIENCY + p["n_wheels"] * P.IDLE_MOTOR_FRACTION * p["motor_power"]
    return v, jnp.where(stall, 0.0, power)


# ----------------------------------------------------------------------------- empirical drive


def _drive_empirical_one(p, slope_deg, soil):
    th = jnp.radians(slope_deg)
    W, crr = p["weight_n"], p["crr"]
    sin_t, cos_t = jnp.sin(jnp.abs(th)), jnp.cos(th)
    uphill = th >= 0
    f_need = jnp.where(uphill, W * (sin_t + crr * cos_t), jnp.maximum(W * (sin_t - crr * cos_t), 0.0))
    f_drive = jnp.where(uphill, f_need, W * crr * cos_t)
    traction = p["grip"] * (1 - soil) * W * cos_t
    util = _safe_div(f_need, traction, jnp.inf)
    torque_wheel = f_need * p["wheel_r"] / p["n_wheels"]
    stall_traction = util > 1.0
    stall_torque = torque_wheel > p["stall_torque"]
    stall = stall_traction | stall_torque
    reason = jnp.where(stall_torque, 2, jnp.where(stall_traction, 1, 0))
    slip = jnp.clip(soil + P.LOAD_SLIP_GAIN * jnp.minimum(util, 1.0) ** 2 * (1 - soil), 0.0, 0.95)
    v, power = _speed_power(p, f_drive, torque_wheel, stall, slip)
    return v, power, slip, stall, reason


# ----------------------------------------------------------------------------- terramechanics


def _moduli(b, soil):
    return (soil["k_c"] + jnp.maximum(b, 0.0) * soil["k_phi"]) * 1e3, soil["n"]


def sinkage_m(load, d, b, soil) -> jax.Array:
    """Static sinkage of a rigid wheel (Bekker closed form), as in ``terramechanics.sinkage_m``."""
    w = jnp.maximum(load, 0.0)
    k, n = _moduli(b, soil)
    base = 3.0 * w / ((3.0 - n) * jnp.maximum(k, T.EPS) * jnp.sqrt(jnp.maximum(d, T.EPS)))
    return base ** (2.0 / (2.0 * n + 1.0))


def compaction_resistance_n(load, d, b, soil) -> jax.Array:
    """Compaction resistance from sinkage, as in ``terramechanics``."""
    z = sinkage_m(load, d, b, soil)
    k, n = _moduli(b, soil)
    return k * z ** (n + 1.0) / (n + 1.0)


def bulldozing_resistance_n(z, d, b, soil, g) -> jax.Array:
    """Bulldozing resistance of the soil wedge ahead of the wheel, as in ``terramechanics``."""
    z = jnp.maximum(z, 0.0)
    d = jnp.maximum(d, T.EPS)
    b = jnp.maximum(b, 0.0)
    kp = jnp.tan(jnp.pi / 4 + jnp.radians(soil["friction_deg"]) / 2) ** 2
    gamma = soil["density_kg_m3"] * g
    full = b * (soil["cohesion_kpa"] * 1e3 * z * 2.0 * jnp.sqrt(kp) + 0.5 * gamma * z**2 * kp)
    ramp = jnp.clip((z / d - T.BULLDOZE_ONSET) / (T.BULLDOZE_FULL - T.BULLDOZE_ONSET), 0.0, 1.0)
    return full * ramp


def max_thrust_n(load, L, b, soil, slip, grouser=1.0) -> jax.Array:
    """Janosi-Hanamoto thrust at a given slip, as in ``terramechanics``."""
    w = jnp.maximum(load, 0.0)
    L = jnp.maximum(L, 0.0)
    limit = jnp.maximum(b, 0.0) * L * soil["cohesion_kpa"] * 1e3 + w * jnp.tan(jnp.radians(soil["friction_deg"]))
    x = jnp.maximum(slip, 0.0) * L / jnp.maximum(soil["shear_k_m"], T.EPS)
    sx = jnp.maximum(x, T.EPS)
    factor = jnp.where(x < 1e-6, x / 2.0, 1.0 - (1.0 - jnp.exp(-sx)) / sx)
    return grouser * limit * factor


def drawbar_pull_n(load, d, b, soil, slip, g, grouser=1.0, rolling=0.0) -> jax.Array:
    """Thrust minus compaction, bulldozing and rolling resistance, as in ``terramechanics``."""
    w = jnp.maximum(load, 0.0)
    z = sinkage_m(w, d, b, soil)
    dd = jnp.maximum(d, 0.0)
    L = jnp.maximum(jnp.sqrt(dd * jnp.maximum(z, 0.0)), T.MIN_CONTACT_FRAC * dd)
    h = max_thrust_n(w, L, b, soil, slip, grouser)
    return h - compaction_resistance_n(w, d, b, soil) - bulldozing_resistance_n(z, d, b, soil, g) - rolling * w


def slip_for_drawbar(req, load, d, b, soil, g, grouser=1.0, rolling=0.0) -> tuple[jax.Array, jax.Array]:
    """(slip, stalled), same bisection as terramechanics.slip_for_drawbar, differentiable via IFT."""
    dp = lambda s: drawbar_pull_n(load, d, b, soil, s, g, grouser, rolling)  # noqa: E731
    shape = jnp.broadcast_shapes(jnp.shape(req), jnp.shape(dp(T.SLIP_MAX)))
    req_sg = lax.stop_gradient(req)
    dp_sg = lambda s: lax.stop_gradient(dp(s))  # noqa: E731

    def body(_, lh):
        lo, hi = lh
        mid = 0.5 * (lo + hi)
        ok = dp_sg(mid) >= req_sg
        return jnp.where(ok, lo, mid), jnp.where(ok, mid, hi)

    _, hi = lax.fori_loop(0, T._BISECT_ITERS, body, (jnp.zeros(shape), jnp.full(shape, T.SLIP_MAX)))
    stalled = dp(T.SLIP_MAX) < req
    zero_ok = dp(0.0) >= req
    interior = ~stalled & ~zero_ok
    # Implicit-function re-attachment: F(s, theta) = DP(s) - req = 0 at the root.
    s0 = lax.stop_gradient(hi)
    F = dp(s0) - req
    dFds = jax.jvp(dp, (s0,), (jnp.ones_like(s0),))[1]
    dFds = lax.stop_gradient(jnp.where(interior & (dFds > 0), dFds, 1.0))
    s_ift = s0 - jnp.where(interior, (F - lax.stop_gradient(F)) / dFds, 0.0)
    slip = jnp.where(stalled, 1.0, jnp.where(zero_ok, 0.0, s_ift))
    return slip, stalled


def _drive_terra_one(p, slope_deg, soil, g):
    th = jnp.radians(slope_deg)
    W, n = p["weight_n"], p["n_wheels"]
    d, b = p["wheel_d"], p["wheel_w"]
    load = W * jnp.cos(th) / n
    grade = W * jnp.sin(th) / n
    grouser = jnp.clip(p["grip"] / P.GROUSER_REF_GRIP, 0.7, 1.3)
    req = jnp.maximum(grade, 0.0)
    slip, stalled_t = slip_for_drawbar(req, load, d, b, soil, g, grouser, P.INTERNAL_ROLLING)
    z = sinkage_m(load, d, b, soil)
    resist = (
        compaction_resistance_n(load, d, b, soil)
        + bulldozing_resistance_n(z, d, b, soil, g)
        + P.INTERNAL_ROLLING * load
    )
    f_wheel = jnp.maximum(grade + resist, 0.0)
    torque_wheel = f_wheel * (p["wheel_r"] - z)
    stall_torque = torque_wheel > p["stall_torque"]
    stall = stalled_t | stall_torque
    reason = jnp.where(stall_torque, 2, jnp.where(stalled_t, 1, 0))
    slip = jnp.clip(slip, 0.0, 0.95)
    v, power = _speed_power(p, f_wheel * n, torque_wheel, stall, slip)
    return v, power, slip, stall, reason


# ----------------------------------------------------------------------------- public kernels


def drive_one(p: dict, route: dict, ms: MissionStatic) -> tuple[jax.Array, ...]:
    """One design (scalar params) over S segments -> (v, power, slip, stall, reason), each (S,).
    reason: 0 none, 1 traction, 2 torque."""
    if ms.drive_model == "terramechanics":
        return _drive_terra_one(p, route["slope_deg"], route["soil"], ms.gravity)
    return _drive_empirical_one(p, route["slope_deg"], route["soil_slip"])


@partial(jax.jit, static_argnums=2)
def drive_segments(params: dict, route: dict, ms: MissionStatic) -> tuple[jax.Array, ...]:
    """N designs x S segments, vmapped over designs. Returns (v, power, slip, stall, reason), each (N, S)."""
    return jax.vmap(drive_one, in_axes=(0, None, None))(params, route, ms)


def traverse_one(p: dict, route: dict, ms: MissionStatic) -> dict:
    """Drive time (h) and drive energy (Wh) of one design over the route, no failures:
    stalled segments are skipped and counted in n_stall."""
    v, power, _, stall, _ = drive_one(p, route, ms)
    dt_s = jnp.where(stall, 0.0, route["segment_m"] / jnp.where(stall, 1.0, v))
    return {
        "drive_time_h": jnp.sum(dt_s) / 3600.0,
        "drive_energy_wh": jnp.sum(power * dt_s) / 3600.0,
        "n_stall": jnp.sum(stall),
    }


@partial(jax.jit, static_argnums=2)
def traverse_totals(params: dict, route: dict, ms: MissionStatic) -> dict:
    """`traverse_one` vmapped over designs: each value has shape (N,)."""
    return jax.vmap(traverse_one, in_axes=(0, None, None))(params, route, ms)


def solar_cumulative_wh(params: dict, ms: MissionStatic, t_h) -> jax.Array:
    """(N, T) array energy delivered from sunrise of sol 0 to each t (closed form)."""
    t = jnp.asarray(t_h, dtype=jnp.float64)
    L, D = ms.sol_length_h, ms.daylight_hours
    sols = jnp.floor(t / L)
    tau = jnp.minimum(t - sols * L, D)
    if ms.sun_profile == "constant":
        per_sol, part = D, tau
    else:
        per_sol = 2 * D / math.pi
        part = D / math.pi * (1 - jnp.cos(math.pi * tau / D))
    return params["solar_peak_w"][:, None] * (sols * per_sol + part)[None, :]


def tip_margin_deg(params: dict, side_slope_deg, slope_deg, rock_m=None) -> jax.Array:
    """(N, S) stability margin, degrees; negative = tips over."""
    side = jnp.abs(jnp.asarray(side_slope_deg, dtype=jnp.float64))[None, :]
    if rock_m is not None:
        limit = jnp.minimum(params["rock_factor"] * params["wheel_d"], P.ROCK_CLEARANCE_FACTOR * params["clearance"])
        lift = jnp.minimum(jnp.asarray(rock_m, dtype=jnp.float64)[None, :], limit[:, None])
        k = jnp.where(params["rock_factor"][:, None] >= 1.0, 0.5, 1.0)
        side = side + jnp.degrees(jnp.arctan2(k * lift, params["track"][:, None]))
    pitch = jnp.abs(jnp.asarray(slope_deg, dtype=jnp.float64))[None, :]
    crit_side = jnp.degrees(jnp.arctan2(params["track"] / 2, params["com_h"]))
    lever = jnp.maximum(params["wheelbase"] / 2 - jnp.abs(params["com_x"]), 1e-3)
    crit_pitch = jnp.degrees(jnp.arctan2(lever, params["com_h"]))
    return jnp.minimum(crit_side[:, None] - side, crit_pitch[:, None] - pitch)


def take(params: dict, i) -> dict:
    """Design i (scalar leaves) from a batched pytree."""
    return jax.tree_util.tree_map(lambda a: a[i], params)


def numpy_traverse_totals(p: P.Params, mission, terrain) -> dict:
    """Reference: the same totals from the NumPy model (for parity tests and benchmarks)."""
    dt = P.drive_segments(p, terrain.slope_deg, terrain.slip, mission, terrain.soft)
    ok = ~dt.stall
    with np.errstate(divide="ignore"):
        dt_s = np.where(ok, terrain.segment_m / np.where(ok, dt.v_mps, 1.0), 0.0)
    return {
        "drive_time_h": dt_s.sum(1) / 3600.0,
        "drive_energy_wh": (dt.power_w * dt_s).sum(1) / 3600.0,
        "n_stall": dt.stall.sum(1),
    }
