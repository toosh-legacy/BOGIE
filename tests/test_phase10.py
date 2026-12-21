"""Phase 10: catalog v2 components, terrain realism, physics v2, real routes."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rover_sim.catalog.compat import ViolationCode, check_compatibility, resolve
from rover_sim.catalog.design import Design, from_rover
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import NEW_SLOTS, PER_WHEEL_SLOTS, SLOTS, load_catalog, none_part_id
from rover_sim.ml.dataset import sample_valid_designs
from rover_sim.sim.physics import (
    NAV_KINDS,
    design_params,
    drive_v2,
    segments_v2,
    soil_v2,
    step_climb_m,
)
from rover_sim.sim.simulator import FailureMode, simulate_batch
from rover_sim.sim.terrain import generate_terrain, golombek_density_per_m2, golombek_q, load_route, profile_stats
from rover_sim.sim.terramechanics import SOILS, drawbar_pull_v2, grouser_thrust_factor, ice_friction_deg

SNAP = Path(__file__).parent / "snapshots" / "v1_results_pre_phase10.json"
OLD_SLOTS = SLOTS[:10]


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


@pytest.fixture(scope="module")
def cat1():
    return load_catalog("v1")


# ----------------------------------------------------------------------------- catalog
def test_v2_has_thirteen_slots_with_real_parts(cat):
    assert cat.version.startswith("v2@")
    assert set(NEW_SLOTS) <= set(SLOTS) and len(SLOTS) == 13
    for s in NEW_SLOTS:
        assert len(cat.real(s)) >= 3, s


def test_v2_rovers_still_sum_to_published_mass(cat):
    for r in cat.rovers.values():
        n = cat.get(r.parts["suspension"]).wheel_count
        m = sum(cat.get(p).mass_kg * (n if s in PER_WHEEL_SLOTS else 1) for s, p in r.parts.items())
        assert m == pytest.approx(r.published_mass_kg, rel=1e-6), r.id


def test_v2_always_on_power_matches_v1(cat, cat1):
    """Avionics power was moved out of the chassis bus load, not added on top."""
    for rid in cat.rovers:
        p2, p1 = resolve(cat, cat.rovers[rid].parts), resolve(cat1, cat1.rovers[rid].parts)
        assert p2["chassis"].avionics_power_w + p2["avionics"].power_w == pytest.approx(p1["chassis"].avionics_power_w)


def test_lunokhod_body_fits_between_its_wheels(cat):
    p = resolve(cat, cat.rovers["lunokhod1"].parts)
    inner_gap = p["suspension"].track_width_m - p["wheel"].width_m
    assert p["chassis"].width_m < inner_gap


def test_v1_catalog_gets_neutral_parts_and_hashes_are_unchanged(cat1):
    for s in NEW_SLOTS:
        assert cat1.slot_ids(s) == [none_part_id(s)]
        assert cat1.get(none_part_id(s)).mass_kg == 0
    old = {s: cat1.rovers["mer"].parts[s] for s in OLD_SLOTS}
    d = Design(parts=old)
    assert set(d.parts) == set(SLOTS)
    assert d.hash == Design(parts={**old, **{s: none_part_id(s) for s in NEW_SLOTS}}).hash
    assert "avionics" not in d.canonical()["parts"]


def test_steering_rule(cat):
    d = (
        from_rover(cat, "lunokhod1")
        .with_part("suspension", "susp_rigid_4w")
        .with_part("steering", "steer_perseverance")
    )
    m = load_mission("mars_rocky_v1")
    d6 = d.with_part("suspension", "susp_mer")
    assert not any(v.code == ViolationCode.STEERING for v in check_compatibility(resolve(cat, d6.parts), m))
    d4 = d.with_part("steering", "steer_perseverance")
    p4 = resolve(cat, d4.parts)
    p4 = {**p4, "steering": p4["steering"].model_copy(update={"steered_wheels": 6})}
    assert any(v.code == ViolationCode.STEERING for v in check_compatibility(p4, m))


# ----------------------------------------------------------------------------- byte identity
def test_old_missions_unchanged_on_v1_catalog(cat1):
    """Results recorded before phase 10 (tests/snapshots/v1_results_pre_phase10.json)."""
    snap = json.loads(SNAP.read_text())
    rng = np.random.default_rng(1234)
    designs = [Design(parts=dict(r.parts)) for r in cat1.rovers.values()]
    for _ in range(20):
        parts = {s: cat1.slot_ids(s)[int(rng.integers(len(cat1.by_slot[s])))] for s in OLD_SLOTS}
        designs.append(
            Design(parts=parts, array_tilt_deg=float(rng.uniform(0, 45)), drive_speed_frac=float(rng.uniform(0.2, 1)))
        )
    for mid, digest in snap.items():
        if mid.startswith("_"):
            continue
        rows = [r.summary() for r in simulate_batch(designs, load_mission(mid), cat1, seed=0)]
        assert hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == digest, mid


def test_new_terrain_features_off_leave_terrain_unchanged():
    m = load_mission("mars_rocky_v1")
    t = generate_terrain(m.terrain, 5)
    assert t.rock_y_m is not None and len(t.rock_y_m) == len(t.rock_size_m)
    assert not t.heading_change_deg.any() and not t.bump_m.any()


# ----------------------------------------------------------------------------- terrain realism
def test_golombek_rapp_matches_fractional_area():
    k = 0.08
    d, n_ge = golombek_density_per_m2(k, 0.1, 3.0, n_grid=4000)
    dens = -np.gradient(n_ge, d)
    area = np.trapezoid(np.pi / 4 * d**2 * dens, d)
    q = golombek_q(k)
    assert area == pytest.approx(k * (np.exp(-q * 0.1) - np.exp(-q * 3.0)), rel=0.03)
    assert np.all(np.diff(n_ge) <= 0)


def test_more_rock_abundance_more_rocks():
    m = load_mission("mars_steep_traverse_v1")
    lo = generate_terrain(m.terrain.model_copy(update={"rock_k": 0.02}), 0)
    hi = generate_terrain(m.terrain.model_copy(update={"rock_k": 0.12}), 0)
    assert len(hi.rock_size_m) > 2 * len(lo.rock_size_m)
    assert np.all(np.abs(hi.rock_y_m) <= m.terrain.rock_band_m)


def test_ripples_craters_and_heading():
    m = load_mission("mars_steep_traverse_v1")
    cfg = m.terrain.model_copy(update={"ripple_fraction": 0.2})
    t = generate_terrain(cfg, 1)
    rip = t.bump_m > 0
    assert rip.any() and t.soft[rip].all() and (t.bump_slope_deg[rip] > 0).all()
    assert t.heading_change_deg.std() > 3
    flat = generate_terrain(cfg.model_copy(update={"crater_per_km": 0.0}), 1)
    assert not np.allclose(flat.side_slope_deg, t.side_slope_deg) or not np.allclose(flat.slope_deg, t.slope_deg)


def test_real_routes_are_cached_with_provenance():
    for rid in ("jezero_m20_v1", "gale_msl_v1"):
        r = load_route(rid)
        assert len(r["slope_deg"]) == r["n_segments"] == 600
        assert len(r["provenance"]["dtm_sha256"]) == 64
        assert np.abs(r["slope_deg"]).max() <= 30
        st = profile_stats(r["slope_deg"], r["segment_m"])
        assert st["slope_corr_m"] >= 5 and 0 < st["slope_std_deg"] < 10


def test_real_route_terrain_follows_profile():
    m = load_mission("mars_gale_real_v1")
    t = generate_terrain(m.terrain, 0)
    r = load_route("gale_msl_v1")
    assert np.array_equal(t.slope_deg, r["slope_deg"]) and t.route_id == "gale_msl_v1"
    assert t.elevation_m[-1] - t.elevation_m[0] > 50  # climbing Mount Sharp


# ----------------------------------------------------------------------------- physics v2
def _p(cat, mission_id, rovers=("perseverance", "mer", "lunokhod1")):
    m = load_mission(mission_id)
    return design_params([from_rover(cat, r) for r in rovers], cat, m), m


def test_step_climb_from_geometry(cat):
    p, _ = _p(cat, "mars_jezero_real_v1")
    h = step_climb_m(p)
    assert np.all(h > 0.2 * p.wheel_d) and np.all(h <= 0.5 * p.wheel_d + p.grouser_h + 1e-9)
    rigid = replace(p, susp_kind=np.full(p.n, 2.0))
    assert np.all(step_climb_m(rigid) <= h)  # rocker-bogie push helps


def test_grousers_and_slip_sinkage():
    s = SOILS["mars_drift_sand"]
    assert grouser_thrust_factor(24, 0.0075, 0.5, 0.09) > 1.0
    base = drawbar_pull_v2(500, 0.5, 0.4, s, 0.3, 3.71, slip_sinkage=0.0)[0]
    deep = (
        drawbar_pull_v2(500, 0.5, 0.4, s, 0.3, 3.71)[2]
        > drawbar_pull_v2(500, 0.5, 0.4, s, 0.3, 3.71, slip_sinkage=0.0)[2]
    )
    grip = drawbar_pull_v2(500, 0.5, 0.4, s, 0.3, 3.71, slip_sinkage=0.0, grousers=1.2)[0]
    assert deep and grip > base
    spread = drawbar_pull_v2(500, 0.5, 0.4, s, 0.3, 3.71, load_spread=0.6)[0]
    assert spread < drawbar_pull_v2(500, 0.5, 0.4, s, 0.3, 3.71)[0]  # uneven load costs pull


def test_ice_friction_rises_as_it_gets_colder():
    assert ice_friction_deg(-160) > ice_friction_deg(-20)
    assert np.tan(np.radians(ice_friction_deg(-175))) == pytest.approx(0.55, abs=0.05)


def test_traction_scales_with_gravity(cat):
    """Same rover, same slope: the stall slope is (nearly) the same on any body because
    traction and grade both scale with g; what changes is dynamic tipping."""
    p, m = _p(cat, "mars_jezero_real_v1", ("perseverance",))
    slopes = np.arange(0, 30, 1.0)
    out = []
    for g in (3.71, 1.62):
        mg = m.model_copy(update={"gravity_mps2": g})
        pg = replace(p, weight_n=p.mass * g)
        soil = soil_v2(pg, mg, np.zeros(len(slopes), bool), len(slopes))
        dr = drive_v2(pg, slopes, mg, soil, np.full((1, len(slopes)), 0.05))
        out.append(slopes[np.argmax(dr.stall[0])] if dr.stall.any() else 99)
    assert abs(out[0] - out[1]) <= 4


def test_dynamic_tipping_worse_in_low_gravity_and_at_speed(cat):
    m = load_mission("mars_steep_traverse_v1")
    t = generate_terrain(m.terrain.model_copy(update={"ripple_fraction": 0.3, "ripple_height_m": 0.3}), 0)
    d = [from_rover(cat, "lunokhod1", drive_speed_frac=1.0), from_rover(cat, "lunokhod1", drive_speed_frac=0.2)]
    shade = np.zeros(t.n_segments, bool)
    tips = {}
    for g in (3.71, 1.62):
        mg = m.model_copy(update={"gravity_mps2": g})
        tips[g] = segments_v2(design_params(d, cat, mg), t, mg, shade, 2).tip_margin
    rip = t.bump_m > 0
    assert tips[1.62][0, rip].mean() < tips[3.71][0, rip].mean()  # low g tips more easily
    assert tips[1.62][0, rip].mean() < tips[1.62][1, rip].mean()  # faster tips more easily


def test_navigation_avoids_rocks_but_drives_slower(cat):
    m = load_mission("mars_steep_traverse_v1")
    cfg = m.terrain.model_copy(update={"rock_k": 0.15, "ground_avoid_fraction": 0.0})
    mm = m.model_copy(update={"terrain": cfg})
    t = generate_terrain(cfg, 0)
    base = from_rover(cat, "curiosity")
    ds = [base, base.with_part("navigation", "nav_blind")]
    v2 = segments_v2(design_params(ds, cat, mm), t, mm, np.zeros(t.n_segments, bool), 2)
    assert v2.blocked[0].sum() < v2.blocked[1].sum()
    assert v2.autonav[0].any() and not v2.autonav[1].any()
    field = t.rock_field & ~v2.blocked[1] & np.isfinite(v2.seg_time_h[0])
    assert v2.seg_time_h[0, field].mean() > v2.seg_time_h[1, field].mean()


def test_stereo_is_blind_in_shadow_but_lidar_is_not(cat):
    m = load_mission("mars_steep_traverse_v1")
    cfg = m.terrain.model_copy(update={"rock_k": 0.15, "ground_avoid_fraction": 0.0})
    mm = m.model_copy(update={"terrain": cfg})
    t = generate_terrain(cfg, 0)
    base = from_rover(cat, "curiosity")
    ds = [base, base.with_part("navigation", "nav_lidar_generic")]
    p = design_params(ds, cat, mm)
    assert NAV_KINDS[int(p.nav_kind[1])] == "lidar"
    dark = segments_v2(p, t, mm, np.ones(t.n_segments, bool), 2).blocked.sum(1)
    lit = segments_v2(p, t, mm, np.zeros(t.n_segments, bool), 2).blocked.sum(1)
    assert dark[0] > lit[0] and dark[1] == lit[1]


def test_steering_costs_on_turns(cat):
    m = load_mission("mars_steep_traverse_v1")
    t = generate_terrain(m.terrain.model_copy(update={"heading_change_std_deg": 40.0, "rock_k": 0.0}), 0)
    base = from_rover(cat, "mer")
    ds = [base, base.with_part("steering", "steer_lunokhod1")]  # explicit vs skid
    v2 = segments_v2(design_params(ds, cat, m), t, m, np.zeros(t.n_segments, bool), 2)
    ok = np.isfinite(v2.seg_time_h).all(0)
    energy = (v2.drive_w * v2.seg_time_h)[:, ok].sum(1)
    assert energy[1] > energy[0]  # skid steering scrubs energy on every turn


# ----------------------------------------------------------------------------- missions
@pytest.mark.parametrize("mid", ["mars_jezero_real_v1", "mars_gale_real_v1"])
def test_real_route_missions_flown_rovers(cat, mid):
    m = load_mission(mid)
    res = dict(zip(cat.rovers, simulate_batch([from_rover(cat, r) for r in cat.rovers], m, cat, seed=0)))
    assert res["perseverance"].mode == FailureMode.SUCCESS
    assert res["curiosity"].mode == FailureMode.SUCCESS
    assert res["sojourner"].mode != FailureMode.SUCCESS  # cannot survive a Mars night in this mission


def test_steep_traverse_tips_rovers_over(cat):
    m = load_mission("mars_steep_traverse_v1")
    ds = sample_valid_designs(cat, m, 150, np.random.default_rng(0))
    modes = Counter()
    for seed in (0, 1):
        modes.update(r.mode for r in simulate_batch(ds, m, cat, seed=seed))
    assert modes[FailureMode.TIP_OVER] > 0
    assert modes[FailureMode.SUCCESS] > 0


@pytest.mark.parametrize("mid", ["lunar_south_pole_v1", "europa_ice_v1"])
def test_hardened_missions_success_rate(cat, mid):
    m = load_mission(mid)
    ds = sample_valid_designs(cat, m, 120, np.random.default_rng(0))
    rate = np.mean([r.completed for r in simulate_batch(ds, m, cat, seed=0)])
    assert 0.05 <= rate <= 0.40, rate
