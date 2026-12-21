"""Bekker-Wong wheel-soil terramechanics (vectorized).

Every function broadcasts with numpy: pass arrays of shape (N,) for designs,
(N, S) for design x segment grids (e.g. ``load[:, None]`` with a soil stack
built by :func:`stack_soils`), or scalars.

Model
-----
* Pressure-sinkage (Bekker): p = (k_c / b + k_phi) z^n.
* Static sinkage of a rigid wheel (Bekker closed form, small-sinkage):
  z0 = (3 W / ((3 - n)(k_c + b k_phi) sqrt(D)))^(2 / (2n + 1)).
* Compaction resistance: R_c = (k_c + b k_phi) z^(n+1) / (n + 1).
* Bulldozing resistance: passive earth pressure on the wheel front,
  R_b = b (c z K_pc + 0.5 gamma z^2 K_p), K_p = tan^2(45 + phi/2), K_pc = 2 sqrt(K_p),
  faded in linearly between z/D = 0.06 and 0.12 and zero below (at shallow
  sinkage the soil is compacted under the wheel rather than pushed ahead of it).
* Thrust (Mohr-Coulomb + Janosi-Hanamoto shear-displacement):
  H = (A c + W tan phi)(1 - K/(s L)(1 - exp(-s L / K))), A = b L,
  L = sqrt(D z) (sinkage chord), floored at ``MIN_CONTACT_FRAC * D`` so a wheel
  on a near-rigid surface keeps a finite patch.
* Drawbar pull: DP = grouser_factor * H - (R_c + R_b + rolling_coeff * W).

Assumptions and limits
----------------------
* Rigid wheel, steady state, flat contact; no tyre deflection, no dynamic
  sinkage, no slip-sinkage coupling, no multipass (each wheel sees virgin soil).
* No grouser mechanics; ``grouser_factor`` (default 1) is a plain multiplier on
  thrust for designs with grousers/paddles.
* Slope handled only through load redistribution (W cos theta per wheel);
  no downslope soil failure, no lateral slip.
* Soil constants are representative literature values, not site measurements;
  results are for ranking designs, not certifying traverses.

Phase 10 additions (used only by physics v2; the functions above are unchanged)
-------------------------------------------------------------------------------
* Slip-sinkage: z(s) = z0 (1 + k_ss s). Driven wheels dig in as they slip
  (Lyasko 2010, J. Terramech. 47(1):21; Ding et al. 2011 measured 1.5-3x the static
  sinkage at high slip); k_ss = 0.6. Pull then peaks at some slip and falls beyond
  it (the wheel digs in and bulldozes), so the slip solver searches only the rising
  branch. Compaction resistance stays at the static sinkage: the extra rut is soil
  excavated and carried backward (Lyasko 2010), not compacted.
* Load sharing: on uneven ground half the wheels carry W (1 + d), half W (1 - d);
  drawbar pull and resistances are averaged over the two, so a suspension that
  spreads load unevenly (large d) loses pull through the overloaded, deeper-sinking
  wheels (sinkage grows faster than linearly with load).
* Grousers: thrust x (1 + min(n_c h / L, 1)), n_c = grousers in the contact patch.
* Ice friction falls with temperature rising toward the melting point (Schulson &
  Fortt 2012, JGR 117:B12204: mu ~0.5-0.6 at ~100 K, ~0.1 near 263 K).

Units: SI everywhere except Soil constants, which are stored as published
(k_c kN/m^(n+1), k_phi kN/m^(n+2), cohesion kPa) and converted internally.
Gravity is always an argument (Mars 3.71, Moon 1.62 m/s^2).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

EPS = 1e-9
MIN_CONTACT_FRAC = 0.05  # minimum contact length as a fraction of wheel diameter
BULLDOZE_ONSET = 0.06  # z/D where bulldozing starts
BULLDOZE_FULL = 0.12  # z/D where it is fully developed
DESIGN_SLIP = 0.6  # slip at which max_slope_deg evaluates drawbar pull
SLIP_MAX = 0.95
_BISECT_ITERS = 40


@dataclass(frozen=True)
class Soil:
    """Bekker / Mohr-Coulomb / Janosi soil constants (fields may be arrays, see stack_soils)."""

    name: str
    n: float  # sinkage exponent
    k_c: float  # cohesive modulus, kN/m^(n+1)
    k_phi: float  # frictional modulus, kN/m^(n+2)
    cohesion_kpa: float
    friction_deg: float
    shear_k_m: float  # Janosi shear deformation modulus K, m
    citation: str = ""
    density_kg_m3: float = 1500.0  # bulk density, used only for bulldozing


SOILS: dict[str, Soil] = {
    s.name: s
    for s in [
        Soil(
            "mars_regolith_nominal",
            n=1.0,
            k_c=1.4,
            k_phi=820.0,
            cohesion_kpa=1.0,
            friction_deg=30.0,
            shear_k_m=0.015,
            density_kg_m3=1500.0,
            citation=(
                "Bekker-type planetary soil moduli (n=1, k_c=1.4, k_phi=820) as used for Mars "
                "in Apostolopoulos 2001 (CMU-RI-TR-01-08) and Wong, Theory of Ground Vehicles; "
                "c, phi within the Mars regolith-simulant range of Ding et al. 2011, J. Terramech. 48(1):27-45)"
            ),
        ),
        Soil(
            "mars_drift_sand",
            n=1.0,
            k_c=1.5,
            k_phi=900.0,
            cohesion_kpa=1.0,
            friction_deg=28.0,
            shear_k_m=0.025,
            density_kg_m3=1300.0,
            citation=(
                "Loose aeolian drift. Viking 'drift material' (Moore et al. 1987, USGS PP-1389) "
                "reports phi ~18 deg, c 0.7-3.0 kPa, rho ~1200 kg/m3, which in this rigid-wheel model leaves every flown rover "
                "unable to cross level drift - contradicted by Sojourner/MER/MSL traverses. "
                "Calibrated to the loose-simulant range (Ding et al. 2011): Curiosity holds "
                "~13 deg, MER ~6 deg, Sojourner ~3 deg at 60% slip (Opportunity's Purgatory "
                "ripple embedding, 2005, is the failure this soil should produce on slopes)."
            ),
        ),
        Soil(
            "mars_duricrust",
            n=1.0,
            k_c=20.0,
            k_phi=2500.0,
            cohesion_kpa=5.5,
            friction_deg=31.0,
            shear_k_m=0.010,
            density_kg_m3=1600.0,
            citation=(
                "Crusted/blocky soil: c ~5.5 kPa, phi ~31 deg after Viking 'blocky material' "
                "(Moore et al. 1987, USGS PP-1389: phi ~30 deg, c 1.5-16 kPa, rho 1600); stiff moduli representative of dense simulants "
                "(Ding et al. 2011; Apostolopoulos 2001)"
            ),
        ),
        Soil(
            "lunar_regolith",
            n=1.0,
            k_c=1.4,
            k_phi=820.0,
            cohesion_kpa=0.17,
            friction_deg=35.0,
            shear_k_m=0.018,
            density_kg_m3=1600.0,
            citation="Lunar soil, Bekker set as reproduced in Wong, Theory of Ground Vehicles (K = 1.78 cm)",
        ),
        Soil(
            "dry_sand",
            n=1.1,
            k_c=0.99,
            k_phi=1528.43,
            cohesion_kpa=1.04,
            friction_deg=28.0,
            shear_k_m=0.025,
            density_kg_m3=1600.0,
            citation="Dry sand (Land Locomotion Lab), Wong, Theory of Ground Vehicles, Ch. 2 terrain-values table",
        ),
        Soil(
            "bedrock",
            n=1.0,
            k_c=1.0e5,
            k_phi=1.0e7,
            cohesion_kpa=0.0,
            friction_deg=33.0,
            shear_k_m=0.001,
            density_kg_m3=2700.0,
            citation=(
                "Idealized rigid rock: near-infinite moduli (zero sinkage), wheel-rock friction "
                "~0.65 (phi 33 deg), tiny shear modulus; modelling convention, cf. Wong"
            ),
        ),
        # ---- phase 9: beyond Mars -------------------------------------------------------
        Soil(
            "lunar_polar_regolith",
            n=1.0,
            k_c=1.0,
            k_phi=500.0,
            cohesion_kpa=0.1,
            friction_deg=30.0,
            shear_k_m=0.022,
            density_kg_m3=1300.0,
            citation=(
                "Loose, cold polar regolith. Carrier, Olhoeft & Mendell (1991), Lunar Sourcebook ch. 9: "
                "upper ~15 cm bulk density 1.3-1.5 g/cm3, cohesion 0.1-1 kPa, phi ~30-35 deg at low density; "
                "Gladstone et al. (2012), JGR 117:E00H04 (LRO LAMP): PSR surface porosity ~70%, 'fluffier' than "
                "equatorial soil. Moduli reduced from Wong's lunar set by ~40% (engineering estimate)."
            ),
        ),
        Soil(
            "water_ice",
            n=1.0,
            k_c=1.0e5,
            k_phi=1.0e7,
            cohesion_kpa=0.0,
            friction_deg=14.0,
            shear_k_m=0.001,
            density_kg_m3=920.0,
            citation=(
                "Cryogenic water ice as a rigid, low-friction surface (mu = tan 14 deg ~0.25). "
                "Schulson & Fortt (2012), JGR 117:B12204, ice-on-ice friction at 98-263 K: mu ~0.05-0.6, "
                "rising as temperature and sliding speed fall; Kietzig, Hatzikiriakos & Englezos (2010), "
                "J. Appl. Phys. 107:081101 (review: no melt-water lubrication far below 0 C, mu ~0.1-0.3 "
                "for solids on very cold ice). Near-infinite moduli = no sinkage (convention as bedrock)."
            ),
        ),
        Soil(
            "titan_organic_sand",
            n=1.0,
            k_c=1.0,
            k_phi=600.0,
            cohesion_kpa=0.5,
            friction_deg=27.0,
            shear_k_m=0.025,
            density_kg_m3=700.0,
            citation=(
                "Titan dune/plain sediment. Zarnecki et al. (2005), Nature 438:792, Huygens SSP penetrometer: "
                "'wet sand or lightly packed snow' with a thin crust; Atkinson et al. (2010), Icarus 210:843 "
                "(soft, weak ground ~tens of kPa bearing); Lorenz et al. (2006), Science 312:724: dunes of "
                "low-density organic grains (~1-1.5 g/cm3 grains, high porosity). Bekker moduli are an "
                "estimate in the loose-sand range (Wong), not a measurement."
            ),
        ),
        Soil(
            "ice_regolith_mix",
            n=1.0,
            k_c=20.0,
            k_phi=5000.0,
            cohesion_kpa=5.0,
            friction_deg=24.0,
            shear_k_m=0.008,
            density_kg_m3=1800.0,
            citation=(
                "Ice-cemented regolith (icy polar soil / Europa non-ice material). Gertsch, Gustafson & "
                "Gertsch (2006), AIP Conf. Proc. 813:1093: frozen lunar simulant stiffens and strengthens "
                "sharply with ice content; Mellor (1979), CRREL Rep. 79-12 (frozen soil). Friction between "
                "ice (mu ~0.25) and dry regolith (mu ~0.7); values are engineering estimates."
            ),
        ),
    ]
}


def stack_soils(soils: list[Soil]) -> Soil:
    """Pack S soils into one Soil whose numeric fields have shape (S,), for (N, S) broadcasting."""
    vals = {}
    for f in fields(Soil):
        col = [getattr(s, f.name) for s in soils]
        vals[f.name] = "|".join(col) if f.type in ("str", str) else np.array(col, dtype=float)
    return Soil(**vals)


def _f(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _moduli(wheel_w, soil: Soil):
    """(k_c + b k_phi) in N/m^(n+1), and n."""
    b = np.maximum(_f(wheel_w), 0.0)
    return (_f(soil.k_c) + b * _f(soil.k_phi)) * 1e3, _f(soil.n)


def sinkage_m(load_n, wheel_d, wheel_w, soil: Soil) -> np.ndarray:
    """Static sinkage of a rigid wheel (m)."""
    w = np.maximum(_f(load_n), 0.0)
    k, n = _moduli(wheel_w, soil)
    root_d = np.sqrt(np.maximum(_f(wheel_d), EPS))
    base = 3.0 * w / ((3.0 - n) * np.maximum(k, EPS) * root_d)
    return base ** (2.0 / (2.0 * n + 1.0))


def contact_length_m(wheel_d, sinkage) -> np.ndarray:
    """Contact length from the sinkage chord, L = sqrt(D z), floored at MIN_CONTACT_FRAC * D."""
    d = np.maximum(_f(wheel_d), 0.0)
    return np.maximum(np.sqrt(d * np.maximum(_f(sinkage), 0.0)), MIN_CONTACT_FRAC * d)


def compaction_resistance_n(load_n, wheel_d, wheel_w, soil: Soil) -> np.ndarray:
    """Soil compaction (rut-making) resistance R_c (N)."""
    z = sinkage_m(load_n, wheel_d, wheel_w, soil)
    k, n = _moduli(wheel_w, soil)
    return k * z ** (n + 1.0) / (n + 1.0)


def bulldozing_resistance_n(sinkage, wheel_d, wheel_w, soil: Soil, gravity) -> np.ndarray:
    """Bulldozing resistance (N): passive earth pressure on the soil wedge ahead of the wheel.

    Zero for z/D < 0.06, ramping linearly to the full value at z/D = 0.12. A simplified
    stand-in for Bekker's bulldozing formula; it matters only for deeply sinking wheels.
    """
    z = np.maximum(_f(sinkage), 0.0)
    d = np.maximum(_f(wheel_d), EPS)
    b = np.maximum(_f(wheel_w), 0.0)
    phi = np.radians(_f(soil.friction_deg))
    kp = np.tan(np.pi / 4 + phi / 2) ** 2
    gamma = _f(soil.density_kg_m3) * _f(gravity)
    full = b * (_f(soil.cohesion_kpa) * 1e3 * z * 2.0 * np.sqrt(kp) + 0.5 * gamma * z**2 * kp)
    ramp = np.clip((z / d - BULLDOZE_ONSET) / (BULLDOZE_FULL - BULLDOZE_ONSET), 0.0, 1.0)
    return full * ramp


def max_thrust_n(load_n, contact_len_m, wheel_w, soil: Soil, slip, grouser_factor=1.0) -> np.ndarray:
    """Gross tractive effort at a given slip (N), Mohr-Coulomb limit times Janosi-Hanamoto factor."""
    w = np.maximum(_f(load_n), 0.0)
    L = np.maximum(_f(contact_len_m), 0.0)
    area = np.maximum(_f(wheel_w), 0.0) * L
    limit = area * _f(soil.cohesion_kpa) * 1e3 + w * np.tan(np.radians(_f(soil.friction_deg)))
    x = np.maximum(_f(slip), 0.0) * L / np.maximum(_f(soil.shear_k_m), EPS)
    safe_x = np.maximum(x, EPS)
    factor = np.where(x < 1e-6, x / 2.0, 1.0 - (1.0 - np.exp(-safe_x)) / safe_x)
    return _f(grouser_factor) * limit * factor


def drawbar_pull_n(
    load_n, wheel_d, wheel_w, soil: Soil, slip, gravity, grouser_factor=1.0, rolling_coeff=0.0
) -> np.ndarray:
    """Net drawbar pull per wheel (N): thrust minus compaction, bulldozing and rolling losses.

    ``rolling_coeff`` covers internal (bearing/drivetrain) losses as a fraction of load;
    default 0 so only soil losses count.
    """
    w = np.maximum(_f(load_n), 0.0)
    z = sinkage_m(w, wheel_d, wheel_w, soil)
    L = contact_length_m(wheel_d, z)
    h = max_thrust_n(w, L, wheel_w, soil, slip, grouser_factor)
    rc = compaction_resistance_n(w, wheel_d, wheel_w, soil)
    rb = bulldozing_resistance_n(z, wheel_d, wheel_w, soil, gravity)
    return h - rc - rb - _f(rolling_coeff) * w


def slip_for_drawbar(
    required_pull_n, load_n, wheel_d, wheel_w, soil: Soil, gravity, grouser_factor=1.0, rolling_coeff=0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Slip in [0, 0.95] at which drawbar pull meets the requirement (vectorized bisection).

    Returns ``(slip, stalled)``. Where even slip 0.95 is not enough, slip is 1.0 and
    stalled is True. Where pull at zero slip already suffices, slip is 0.
    """
    req = _f(required_pull_n)
    args = (load_n, wheel_d, wheel_w, soil)
    kw = dict(gravity=gravity, grouser_factor=grouser_factor, rolling_coeff=rolling_coeff)
    dp_hi = drawbar_pull_n(*args, slip=SLIP_MAX, **kw)
    shape = np.broadcast(req, dp_hi).shape
    lo = np.zeros(shape)
    hi = np.full(shape, SLIP_MAX)
    for _ in range(_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        ok = drawbar_pull_n(*args, slip=mid, **kw) >= req
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    stalled = np.broadcast_to(dp_hi < req, shape).copy()
    zero_ok = np.broadcast_to(drawbar_pull_n(*args, slip=0.0, **kw) >= req, shape)
    slip = np.where(stalled, 1.0, np.where(zero_ok, 0.0, hi))
    return slip, stalled


def max_slope_deg(
    mass_kg,
    n_wheels,
    wheel_d,
    wheel_w,
    soil: Soil,
    gravity,
    grouser_factor=1.0,
    rolling_coeff=0.0,
    slip=DESIGN_SLIP,
    max_deg=60.0,
) -> np.ndarray:
    """Steepest slope (deg) where per-wheel drawbar pull at ``slip`` >= W sin(theta) / n_wheels.

    Per-wheel load is W cos(theta) / n_wheels with W = mass * gravity. Solved by bisection
    on [0, max_deg]; returns 0 if the rover cannot hold even flat ground at that slip.
    """
    W = np.maximum(_f(mass_kg), 0.0) * _f(gravity)
    nw = np.maximum(_f(n_wheels), 1.0)

    def margin(th_deg):
        th = np.radians(th_deg)
        dp = drawbar_pull_n(W * np.cos(th) / nw, wheel_d, wheel_w, soil, slip, gravity, grouser_factor, rolling_coeff)
        return dp - W * np.sin(th) / nw

    m0 = margin(0.0)
    shape = np.broadcast(m0, margin(max_deg)).shape
    lo = np.zeros(shape)
    hi = np.full(shape, float(max_deg))
    top_ok = np.broadcast_to(margin(max_deg) >= 0, shape)
    for _ in range(_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        ok = margin(mid) >= 0
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    out = np.where(top_ok, float(max_deg), lo)
    return np.where(np.broadcast_to(m0 < 0, shape), 0.0, out)


# ----------------------------------------------------------------------------- phase 10 (physics v2)
SLIP_SINKAGE_K = 0.6  # sinkage x1.36 at 60% slip: low end of Ding et al. 2011's 1.5-3x at high slip
ICE_MU_T_K = (98.0, 263.0)
ICE_MU = (0.55, 0.08)


def ice_friction_deg(temp_c) -> np.ndarray:
    """Friction angle of cryogenic water ice at `temp_c` (Schulson & Fortt 2012, linear in T)."""
    t = _f(temp_c) + 273.15
    mu = np.interp(t, ICE_MU_T_K, ICE_MU)
    return np.degrees(np.arctan(mu))


def grouser_thrust_factor(n_grousers, grouser_h, wheel_d, contact_len) -> np.ndarray:
    """Thrust multiplier from grousers: 1 + min(n_contact h / L, 1); 1 where there are none."""
    L = np.maximum(_f(contact_len), EPS)
    n_c = np.maximum(_f(n_grousers) * L / (np.pi * np.maximum(_f(wheel_d), EPS)), np.minimum(_f(n_grousers), 1.0))
    return 1.0 + np.minimum(n_c * _f(grouser_h) / L, 1.0)


def _wheel_terms(load_n, wheel_d, wheel_w, soil: Soil, slip, gravity, slip_sinkage, grousers):
    """(thrust, compaction + bulldozing resistance, sinkage) for one wheel load class."""
    w = np.maximum(_f(load_n), 0.0)
    z0 = sinkage_m(w, wheel_d, wheel_w, soil)
    z = z0 * (1.0 + _f(slip_sinkage) * np.maximum(_f(slip), 0.0))
    L = contact_length_m(wheel_d, z)
    k, n = _moduli(wheel_w, soil)
    # Slip sinkage is excavation (soil carried backward), not extra compaction: compaction stays at
    # the static sinkage; the deeper rut lengthens the shear patch and feeds bulldozing.
    rc = k * z0 ** (n + 1.0) / (n + 1.0)
    rb = bulldozing_resistance_n(z, wheel_d, wheel_w, soil, gravity)
    gf = grousers(L) if callable(grousers) else _f(grousers)
    h = max_thrust_n(w, L, wheel_w, soil, slip, gf)
    return h, rc + rb, z


def drawbar_pull_v2(
    load_n,
    wheel_d,
    wheel_w,
    soil: Soil,
    slip,
    gravity,
    *,
    load_spread=0.0,
    slip_sinkage=SLIP_SINKAGE_K,
    grousers=1.0,
    rolling_coeff=0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean per-wheel (drawbar pull, soil resistance, sinkage) with load sharing and slip-sinkage.

    `grousers` is a thrust multiplier or a callable contact_len -> multiplier.
    """
    dp = res = zz = 0.0
    for sgn in (1.0, -1.0):
        w = _f(load_n) * (1.0 + sgn * _f(load_spread))
        h, r, z = _wheel_terms(w, wheel_d, wheel_w, soil, slip, gravity, slip_sinkage, grousers)
        dp = dp + 0.5 * (h - r - _f(rolling_coeff) * w)
        res = res + 0.5 * r
        zz = zz + 0.5 * z
    return dp, res, zz


def slip_for_pull(
    pull_fn, required_pull_n, slip_max=SLIP_MAX, iters=_BISECT_ITERS, grid=16
) -> tuple[np.ndarray, np.ndarray]:
    """Smallest slip with pull_fn(slip) >= required, searched on the rising branch only
    (pull can fall past its peak once slip-sinkage digs the wheel in).
    Returns (slip, stalled); stalled where even the peak pull is not enough (slip reported as 1)."""
    req = _f(required_pull_n)
    ss = np.linspace(0.0, slip_max, grid)
    vals = np.stack(np.broadcast_arrays(*[pull_fn(x) for x in ss]))
    shape = np.broadcast(req, vals[0]).shape
    peak = ss[np.argmax(vals, axis=0)]
    dp_peak = np.max(vals, axis=0)
    lo, hi = np.zeros(shape), np.broadcast_to(peak, shape).astype(float)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok = pull_fn(mid) >= req
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    stalled = np.broadcast_to(dp_peak < req, shape).copy()
    zero_ok = np.broadcast_to(vals[0] >= req, shape)
    return np.where(stalled, 1.0, np.where(zero_ok, 0.0, hi)), stalled
