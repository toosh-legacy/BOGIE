"""Self-fixing (Phase 6): diagnose a failed design, propose minimal repairs, verify by simulation.

F6.1 diagnose      failure mode + margins + design -> ordered suspect subsystems with evidence
F6.2 propose       single-slot swaps that improve the diagnosed quantity, compatible and under
                   the mass cap, ranked by gain vs swap cost (or by a surrogate if given)
F6.3 repair_loop   diagnose -> propose -> simulate the top repair -> keep it if the score rose;
                   stop on SUCCESS or when the simulation budget is spent
F6.4 gallery       before/after schematics, what changed and why

A repair is never accepted on prediction alone: every accepted step was simulated.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path

import numpy as np

from rover_sim.catalog.compat import daily_baseline_wh, daily_energy_in_wh, is_compatible, resolve, total_mass
from rover_sim.catalog.design import Design, from_rover
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.sim.simulator import FailureMode, Result, simulate
from rover_sim.viz.gallery import GalleryEntry, export_gallery

# Documented crippling for the demo: Perseverance with Sojourner's battery.
CRIPPLED = {"base": "perseverance", "swap": {"battery": "batt_sojourner"}}


def crippled_perseverance(cat: Catalog) -> Design:
    """Perseverance with deliberately bad swaps, the standard repair demo case."""
    d = from_rover(cat, CRIPPLED["base"])
    for s, pid in CRIPPLED["swap"].items():
        d = d.with_part(s, pid)
    return d


# ----------------------------------------------------------------------------- F6.1

SUSPECTS: dict[str, list[str]] = {
    "ENERGY_DEATH": ["power", "battery", "heater"],
    "COLD_SOAK": ["heater", "power"],
    "SLOPE_STALL": ["motor", "wheel"],
    "ROCK_BLOCK": ["wheel", "suspension"],
    "TIP_OVER": ["mast", "suspension", "arm"],
    "TIMEOUT": ["motor", "power"],
}


def _metric(mode: str, slot: str, cat: Catalog, mission: Mission, parts: dict, tilt: float) -> float:
    """The quantity a repair in `slot` should increase, given the failure mode."""
    p = parts[slot]
    if slot == "power":
        if mode == "COLD_SOAK":
            return p.rtg_power_w if p.kind == "rtg" else 0.0
        return daily_energy_in_wh(parts, mission, tilt)
    if slot == "battery":
        return p.capacity_wh
    if slot == "heater":
        return p.rhu_thermal_w + p.power_w if mode == "COLD_SOAK" else -p.power_w
    if slot == "motor":
        return p.max_speed_mps if mode == "TIMEOUT" else p.stall_torque_nm
    if slot == "wheel":
        return p.grip * p.diameter_m if mode == "SLOPE_STALL" else p.diameter_m
    if slot == "suspension":
        return p.track_width_m if mode == "TIP_OVER" else p.ground_clearance_m
    if slot == "mast":
        return -p.height_m
    if slot == "arm":
        return -p.mass_kg
    return 0.0


@dataclass
class Diagnosis:
    """Failure mode, ordered suspect subsystems and the evidence behind them."""

    mode: str
    subsystems: list[str]
    evidence: list[str]
    fail_x_m: float | None = None


def diagnose(d: Design, r: Result, cat: Catalog, mission: Mission) -> Diagnosis | None:
    """Diagnose a failed result into suspect subsystems with evidence; None on success."""
    mode = r.mode.value if hasattr(r.mode, "value") else str(r.mode)
    if mode == "SUCCESS":
        return None
    parts = resolve(cat, d.parts)
    ev = [
        f"failed with {mode} at {r.fail_x_m:.0f} m ({r.progress:.0%} of route)"
        if r.fail_x_m is not None
        else f"failed with {mode}"
    ]
    subs = list(SUSPECTS[mode])
    if mode == "ENERGY_DEATH":
        e_in, base = daily_energy_in_wh(parts, mission, d.array_tilt_deg), daily_baseline_wh(parts, mission)
        ev.append(
            f"daily energy in {e_in:.0f} Wh vs standby need {base:.0f} Wh; battery {parts['battery'].capacity_wh:.0f} Wh"
        )
        if e_in < 1.2 * base:
            ev.append("generation barely covers standby: power subsystem undersized")
        else:
            ev.append("generation covers standby: storage cannot bridge night + driving")
    elif mode == "COLD_SOAK":
        ev.append(
            f"thermal margin {r.thermal_margin_w:.1f} W; heater {parts['heater'].power_w:.0f} W + RHU {parts['heater'].rhu_thermal_w:.0f} W"
        )
    elif mode == "SLOPE_STALL":
        ev.append(f"motor stall torque {parts['motor'].stall_torque_nm:.0f} N·m, wheel grip {parts['wheel'].grip:.2f}")
    elif mode == "ROCK_BLOCK":
        ev.append(
            f"wheel diameter {parts['wheel'].diameter_m:.2f} m, clearance {parts['suspension'].ground_clearance_m:.2f} m, {parts['suspension'].kind}"
        )
    elif mode == "TIP_OVER":
        ev.append(
            f"stability margin {r.stability_margin_deg:.1f}°; mast {parts['mast'].height_m:.2f} m, track {parts['suspension'].track_width_m:.2f} m"
        )
    elif mode == "TIMEOUT":
        ev.append(f"motor speed {parts['motor'].max_speed_mps:.3f} m/s at speed fraction {d.drive_speed_frac:.2f}")
    return Diagnosis(mode, subs, ev, r.fail_x_m)


# ----------------------------------------------------------------------------- F6.2


@dataclass
class Repair:
    """A single-slot swap candidate with its expected gain and cost."""

    design: Design
    slot: str
    old: str
    new: str
    gain: float
    cost: float
    rank_key: float
    why: str


def propose_repairs(
    d: Design,
    dg: Diagnosis,
    cat: Catalog,
    mission: Mission,
    k: int = 10,
    predict: Callable[[list[Design]], np.ndarray] | None = None,
    exclude: set[str] = frozenset(),
) -> list[Repair]:
    """Single-slot swaps that improve the diagnosed metric. rank_key ascending = try first."""
    parts = resolve(cat, d.parts)
    m0 = total_mass(parts)
    out: list[Repair] = []
    for prio, slot in enumerate(dg.subsystems):
        base = _metric(dg.mode, slot, cat, mission, parts, d.array_tilt_deg)
        for pid in cat.slot_ids(slot):
            if pid == d.parts[slot]:
                continue
            nd = d.with_part(slot, pid)
            if nd.hash in exclude:
                continue
            np_ = resolve(cat, nd.parts)
            if not is_compatible(np_, mission, nd.array_tilt_deg):
                continue
            val = _metric(dg.mode, slot, cat, mission, np_, nd.array_tilt_deg)
            if val <= base:
                continue
            gain = float(min((val - base) / (abs(base) + 1e-9), 2.0))
            cost = float(max(total_mass(np_) - m0, 0.0) / mission.mass_cap_kg)
            key = cost - gain + 0.05 * prio
            out.append(
                Repair(
                    nd, slot, d.parts[slot], pid, gain, cost, key, f"{dg.mode}: raise {slot} ({base:.3g} -> {val:.3g})"
                )
            )
    if predict is not None and out:
        pred = predict([r.design for r in out])
        for r, p in zip(out, pred):
            r.rank_key = r.cost - float(p)
    out.sort(key=lambda r: r.rank_key)
    return out[:k]


# ----------------------------------------------------------------------------- F6.3


@dataclass
class RepairStep:
    """One simulated repair attempt and why it was tried."""

    diagnosis: dict
    tried: str
    slot: str
    old: str
    new: str
    why: str
    before_mode: str
    before_score: float
    after_mode: str
    after_score: float
    accepted: bool


@dataclass
class RepairTrace:
    """A full repair run: start and final designs and results, steps and simulations used."""

    start: Design
    final: Design
    start_result: Result
    final_result: Result
    steps: list[RepairStep] = field(default_factory=list)
    sims_used: int = 0

    def to_json(self) -> dict:
        """JSON-ready summary of the repair run."""
        return {
            "start": self.start.hash,
            "final": self.final.hash,
            "sims_used": self.sims_used,
            "start_mode": self.start_result.mode.value,
            "final_mode": self.final_result.mode.value,
            "start_score": self.start_result.score,
            "final_score": self.final_result.score,
            "steps": [asdict(s) for s in self.steps],
        }


def repair_loop(
    d: Design,
    cat: Catalog,
    mission: Mission,
    budget: int = 10,
    seed: int = 0,
    predict: Callable[[list[Design]], np.ndarray] | None = None,
) -> RepairTrace:
    """Budget counts simulator calls for repair candidates (the initial run is free: it is the input)."""
    cur, cur_r = d, simulate(d, mission, cat, seed=seed)
    trace = RepairTrace(d, d, cur_r, cur_r)
    tried: set[str] = {d.hash}
    while cur_r.mode != FailureMode.SUCCESS and trace.sims_used < budget:
        dg = diagnose(cur, cur_r, cat, mission)
        reps = propose_repairs(cur, dg, cat, mission, k=1, predict=predict, exclude=tried)
        if not reps:
            break
        rp = reps[0]
        tried.add(rp.design.hash)
        r = simulate(rp.design, mission, cat, seed=seed)
        trace.sims_used += 1
        ok = r.score > cur_r.score
        trace.steps.append(
            RepairStep(
                asdict(dg),
                rp.design.hash,
                rp.slot,
                rp.old,
                rp.new,
                rp.why,
                cur_r.mode.value,
                cur_r.score,
                r.mode.value,
                r.score,
                ok,
            )
        )
        if ok:
            cur, cur_r = rp.design, r
    trace.final, trace.final_result = cur, cur_r
    return trace


# ----------------------------------------------------------------------------- F6.4


def design_diff(a: Design, b: Design) -> dict:
    """Slots and knobs that differ between two designs, as ``{name: [a, b]}``."""
    parts = {s: [a.parts[s], b.parts[s]] for s in SLOTS if a.parts[s] != b.parts[s]}
    knobs = {
        k: [getattr(a, k), getattr(b, k)]
        for k in ("array_tilt_deg", "drive_speed_frac")
        if getattr(a, k) != getattr(b, k)
    }
    return {"parts": parts, "knobs": knobs}


def export_repair_gallery(cases: list[tuple[str, RepairTrace]], cat: Catalog, out_dir: Path | str) -> Path:
    """Before/after schematics and a JSON record of each repair case."""
    out = Path(out_dir)
    entries, records = [], []
    for label, t in cases:
        for tag, dsg, res in (("before", t.start, t.start_result), ("after", t.final, t.final_result)):
            entries.append(
                GalleryEntry(design=dsg, label=f"{label} — {tag}", score=res.score, failure_mode=res.mode.value)
            )
        diff = design_diff(t.start, t.final)
        accepted = [s for s in t.steps if s.accepted]
        records.append(
            {
                "label": label,
                "before": {
                    "hash": t.start.hash,
                    "mode": t.start_result.mode.value,
                    "score": t.start_result.score,
                    "fail_x_m": t.start_result.fail_x_m,
                },
                "after": {
                    "hash": t.final.hash,
                    "mode": t.final_result.mode.value,
                    "score": t.final_result.score,
                    "fail_x_m": t.final_result.fail_x_m,
                },
                "diff": diff,
                "why": [
                    f"{s.slot}: {s.old} -> {s.new} ({s.why}; {s.before_mode} {s.before_score:.3f} -> {s.after_mode} {s.after_score:.3f})"
                    for s in accepted
                ],
                "evidence": accepted[0].diagnosis["evidence"]
                if accepted
                else (t.steps[0].diagnosis["evidence"] if t.steps else []),
                "trace": t.to_json(),
            }
        )
    export_gallery(
        entries, cat, out, title="BOGIE repairs", provenance="before/after, verified by simulation", png=False
    )
    (out / "repairs.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    # prepend a plain change log to the generated gallery page
    page = (out / "index.html").read_text(encoding="utf-8")
    log = "".join(
        f"<section class='repair'><h2>{escape(r['label'])}</h2><p>{escape(r['before']['mode'])} → {escape(r['after']['mode'])}</p><ul>"
        + "".join(f"<li>{escape(w)}</li>" for w in r["why"])
        + "</ul></section>"
        for r in records
    )
    (out / "index.html").write_text(page.replace("<main>", f"<main>{log}", 1), encoding="utf-8", newline="\n")
    return out
