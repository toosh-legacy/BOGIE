"""Generate -> CAD -> physics: carry proposed designs through every fidelity tier.

A design proposed by the cVAE (or any other source) has only been judged by the fast simulator,
which reasons about lumped parameters: it never sees the parts as solids. This module runs each
design through the tiers in order of cost and records why it drops out:

    1. fast simulator  ``ml.generative.verify`` on several terrain seeds (robust success = all seeds)
    2. CAD             ``geometry.cad.build_rover_solid`` (OpenCascade B-rep) + ``geometry.cad.feasibility``:
                       wheel and moving-part interference, ground contact at rest, rocker/bogie
                       swing, CAD vs layout mass properties
    3. MuJoCo          ``fidelity.mujoco_rover.drive_route`` on the route's hardest window
                       (only for designs that passed 1 and 2; ~10 s per drive)
    4. export          STEP (exact B-rep) and GLB (tessellated, for the web viewer) of survivors

CAD feasibility also feeds back into generation. ``CadFeasibilityFilter`` is the exact check as an
``accept`` callable for ``ml.generative.generate`` (reject and resample); ``LearnedCadFilter`` is a
logistic classifier on cheap layout features, fitted to CAD verdicts, that screens designs without
building solids.

Where it stops being true: the CAD solids are schematic (boxes, cylinders, bars placed by
``geometry.layout``), so a CAD failure means "this layout cannot be drawn without parts colliding",
not "this exact rover would fail". The articulation sweep uses an assumed minimum swing
(``geometry.cad.ARTICULATION_DEG``). The MuJoCo drive covers one 12 m window, not the whole route.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.fidelity.multifidelity import FidelityCorrection
from rover_sim.geometry.layout import layout

WEB_GLB_TOL_M = 0.01  # linear deflection for web GLBs (1 cm facets; ~40 kB per rover with export_glb_compact)
WEB_GLB_ANG_TOL = 0.5  # rad
STEP_GLB_TOL_M = 0.002  # full-resolution GLB written next to the STEP file


def cad_available() -> bool:
    """True when build123d (OpenCascade) can be imported."""
    try:
        import build123d  # noqa: F401
    except ImportError:
        return False
    return True


def mujoco_available() -> bool:
    """True when the MuJoCo Python bindings can be imported."""
    try:
        import mujoco  # noqa: F401
    except ImportError:
        return False
    return True


# ----------------------------------------------------------------------------- stages


def cad_check(design: Design, cat: Catalog) -> tuple[dict, object]:
    """Build the B-rep assembly and run ``geometry.cad.feasibility``; returns (verdict, RoverCAD)."""
    from rover_sim.geometry.cad import build_rover_solid, feasibility

    cad = build_rover_solid(design, cat)
    return feasibility(cad), cad


def export_cad(cad, out_dir: Path, stem: str) -> dict[str, str]:
    """Write ``<stem>.step`` (exact B-rep) and a full-resolution ``<stem>.glb`` under ``out_dir``."""
    from rover_sim.geometry.cad import export_step_file

    step = export_step_file(cad, out_dir / f"{stem}.step")
    glb = export_glb(cad, out_dir / f"{stem}.glb", web=False)
    return {"step": step.as_posix(), "glb": glb.as_posix()}


def export_glb(cad, path: Path, web: bool = True) -> Path:
    """GLB of a rover: compact (positions only, ~40 kB) for the web, or OCCT's full-resolution writer."""
    from rover_sim.geometry.cad import export_glb_compact, export_glb_file

    if web:
        return export_glb_compact(cad, path, WEB_GLB_TOL_M, WEB_GLB_ANG_TOL)
    return export_glb_file(cad, path, STEP_GLB_TOL_M)


def drive_check(
    design: Design,
    cat: Catalog,
    mission: Mission,
    terrain,
    section_m: float = 12.0,
    window: str = "mixed",
    seed: int = 0,
) -> dict:
    """MuJoCo drive of the CAD-built rover over the route's hardest ``window``; trimmed DriveResult JSON."""
    from rover_sim.fidelity.mujoco_rover import drive_route, hardest_start

    st = hardest_start(terrain, section_m, window)
    r = drive_route(design, cat, mission, terrain, section_m, seed=seed, start_m=st)
    keep = ("start_m", "section_m", "distance_m", "max_roll_deg", "max_pitch_deg", "energy_j_per_m", "wall_s")
    out = {k: round(float(getattr(r, k)), 3) for k in keep}
    return {**out, "outcome": r.outcome, "passed": r.outcome == "pass", "window": window}


# ----------------------------------------------------------------------------- reports


@dataclass
class DesignReport:
    """One design's verdict at every tier, plus exported file paths and per-stage wall time."""

    design_hash: str
    design: dict
    sim: dict  # robust_success, success_frac, mean_score, modes
    cad: dict | None = None  # geometry.cad.feasibility summary, or None when the stage was not run
    drive: dict | None = None  # drive_check output, or None when not driven
    files: dict[str, str] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    drive_pending: bool = False  # eligible for MuJoCo but over the ``max_drives`` cap

    @property
    def survived(self) -> bool:
        """Passed every tier that was run (fast sim on all seeds, CAD, MuJoCo); False while a drive is pending."""
        ok = self.sim["robust_success"] and not self.drive_pending
        if self.cad is not None:
            ok = ok and self.cad["passed"]
        if self.drive is not None:
            ok = ok and self.drive["passed"]
        return bool(ok)

    def to_json(self) -> dict:
        """All fields plus ``survived``, JSON-ready."""
        return {**asdict(self), "survived": self.survived}


def _cad_summary(f: dict) -> dict:
    """The parts of a feasibility verdict worth keeping in a report (drops raw overlap lists)."""
    return {
        "passed": f["passed"],
        "failures": f["failures"],
        "warnings": f["warnings"],
        "body_ground_m": f["clearance"]["body_ground_m"],
        "min_wheel_gap_m": f["clearance"]["min_wheel_gap_m"],
        "com_delta_m": f["mass"]["com_delta_m"],
        "free_swing_deg": f["articulation"]["free_deg"],
    }


@dataclass
class PipelineReport:
    """Per-design reports for one mission, plus stage rates, failure counts and timings."""

    mission: str
    designs: list[DesignReport]
    stages: dict  # which tiers ran

    def summary(self) -> dict:
        """Stage pass rates, CAD failure modes and mean wall time per stage."""
        rs = self.designs
        n = len(rs)
        fast = [r for r in rs if r.sim["robust_success"]]
        cad_run = [r for r in rs if r.cad is not None]
        cad_ok = [r for r in cad_run if r.cad["passed"]]
        fast_cad = [r for r in fast if r.cad is not None]
        driven = [r for r in rs if r.drive is not None]
        modes = Counter(k for r in cad_run for k in r.cad["failures"])
        warn = Counter(k for r in cad_run for k in r.cad["warnings"])
        drive_out = Counter(r.drive["outcome"] for r in driven)

        def rate(a: list, b: list) -> float | None:
            return round(len(a) / len(b), 4) if b else None

        pending = sum(r.drive_pending for r in rs)
        p_drive = len([r for r in driven if r.drive["passed"]]) / len(driven) if driven else 0.0
        surv = (sum(r.survived for r in rs) + pending * p_drive) / n if n else None

        def mean_t(stage: str) -> float | None:
            ts = [r.timings[stage] for r in rs if stage in r.timings]
            return round(float(np.mean(ts)), 3) if ts else None

        return {
            "mission": self.mission,
            "n": n,
            "stages": self.stages,
            "fast_robust_rate": rate(fast, rs),
            "cad_feasible_rate": rate(cad_ok, cad_run),
            "cad_fail_given_fast_pass": rate([r for r in fast_cad if not r.cad["passed"]], fast_cad),
            "cad_failure_modes": dict(modes),
            "cad_warnings": dict(warn),
            "n_driven": len(driven),
            "mujoco_pass_rate": rate([r for r in driven if r.drive["passed"]], driven),
            "mujoco_outcomes": dict(drive_out),
            "survival_rate": None if surv is None else round(surv, 4),
            "survival_estimated": pending > 0,  # capped drives: pending designs counted at the driven pass rate
            "n_drive_pending": pending,
            "n_survivors": sum(r.survived for r in rs),
            "mean_stage_s": {s: mean_t(s) for s in ("sim", "cad", "drive", "export")},
        }

    def to_json(self) -> dict:
        """Summary plus every design report."""
        return {"summary": self.summary(), "designs": [r.to_json() for r in self.designs]}


def run_pipeline(
    designs: Sequence[Design],
    mission: Mission,
    cat: Catalog,
    sim_seeds: Sequence[int] = (0, 1, 2),
    cad: bool = True,
    mujoco: bool = False,
    out_dir: Path | str | None = None,
    max_drives: int | None = None,
    section_m: float = 12.0,
    window: str = "mixed",
    terrain_seed: int = 0,
    sim: tuple[np.ndarray, np.ndarray, list[list[str]]] | None = None,
    log=None,
) -> PipelineReport:
    """Run fast sim -> CAD -> MuJoCo -> export on ``designs`` and return a typed report.

    CAD runs on every design (it is cheap, ~0.5 s, and its failure rate on fast-sim failures is
    informative too). MuJoCo drives only designs that passed the fast simulator on every seed and
    the CAD checks, at most ``max_drives`` of them, in the order given. STEP and GLB files are
    written to ``out_dir`` for survivors. ``sim`` passes precomputed ``ml.generative.verify``
    output (scores, success, modes) for ``sim_seeds`` to skip re-simulation.
    """
    from rover_sim.ml.generative import verify

    designs = list(designs)
    out = Path(out_dir) if out_dir is not None else None
    if cad and not cad_available():
        raise RuntimeError("CAD stage needs build123d: pip install -e '.[cad]'")
    if mujoco and not (cad_available() and mujoco_available()):
        raise RuntimeError("MuJoCo stage needs mujoco and build123d: pip install -e '.[physics,cad]'")
    t0 = time.perf_counter()
    scores, succ, modes = sim if sim is not None else verify(designs, mission, cat, sim_seeds)
    sim_s = (time.perf_counter() - t0) / max(len(designs), 1)
    terrain = None
    if mujoco:
        from rover_sim.sim.terrain import generate_terrain

        terrain = generate_terrain(mission.terrain, terrain_seed)
    reports: list[DesignReport] = []
    n_drives = 0
    for i, d in enumerate(designs):
        rep = DesignReport(
            d.hash,
            d.model_dump(),
            {
                "robust_success": bool(succ[i].all()),
                "success_frac": round(float(succ[i].mean()), 4),
                "mean_score": round(float(scores[i].mean()), 4),
                "modes": modes[i],
            },
            timings={"sim": round(sim_s, 4)},
        )
        solid = None
        if cad:
            t = time.perf_counter()
            verdict, solid = cad_check(d, cat)
            rep.cad = _cad_summary(verdict)
            rep.timings["cad"] = round(time.perf_counter() - t, 3)
        can_drive = rep.sim["robust_success"] and (rep.cad is None or rep.cad["passed"])
        if mujoco and can_drive and max_drives is not None and n_drives >= max_drives:
            rep.drive_pending = True
        elif mujoco and can_drive:
            t = time.perf_counter()
            rep.drive = drive_check(d, cat, mission, terrain, section_m, window, terrain_seed)
            rep.timings["drive"] = round(time.perf_counter() - t, 3)
            n_drives += 1
        if out is not None and solid is not None and rep.survived:
            t = time.perf_counter()
            rep.files = export_cad(solid, out, d.hash)
            rep.timings["export"] = round(time.perf_counter() - t, 3)
        if log:
            log(_line(rep))
        reports.append(rep)
    return PipelineReport(mission.id, reports, {"sim_seeds": list(sim_seeds), "cad": cad, "mujoco": mujoco})


def _line(r: DesignReport) -> str:
    """One status line per design for progress logs."""
    sim = "ROBUST" if r.sim["robust_success"] else "/".join(r.sim["modes"])
    cad = "-" if r.cad is None else ("ok" if r.cad["passed"] else ",".join(r.cad["failures"]))
    drv = "-" if r.drive is None else f"{r.drive['outcome']} {r.drive['distance_m']:.1f} m"
    return f"  {r.design_hash}  sim {sim:<14s} cad {cad:<22s} mujoco {drv:<14s} {'SURVIVES' if r.survived else ''}"


# ----------------------------------------------------------------------------- feedback into generation


class CadFeasibilityFilter:
    """Exact CAD-feasibility check as an ``accept`` callable for ``ml.generative.generate``.

    Caches verdicts by design hash and counts checks and failure modes, so the cost and the
    raw feasibility rate of what the generator proposed can be reported afterwards.
    """

    def __init__(self) -> None:
        self.verdicts: dict[str, dict] = {}
        self.wall_s = 0.0

    def __call__(self, designs: list[Design], cat: Catalog) -> np.ndarray:
        """True per design that passes ``geometry.cad.feasibility``."""
        out = []
        for d in designs:
            if d.hash not in self.verdicts:
                t = time.perf_counter()
                self.verdicts[d.hash] = _cad_summary(cad_check(d, cat)[0])
                self.wall_s += time.perf_counter() - t
            out.append(self.verdicts[d.hash]["passed"])
        return np.array(out, bool)

    def stats(self) -> dict:
        """Checks run, pass fraction, failure modes and mean seconds per check."""
        v = list(self.verdicts.values())
        return {
            "checked": len(v),
            "pass_frac": round(sum(x["passed"] for x in v) / max(len(v), 1), 4),
            "failure_modes": dict(Counter(k for x in v for k in x["failures"])),
            "mean_check_s": round(self.wall_s / max(len(v), 1), 3),
        }


CAD_FEATURES = (
    "side_gap_over_r",  # lateral gap between tyre inner face and body side, / wheel radius
    "lift_over_r",  # body underside height above the wheel tops, / wheel radius
    "wheel_gap_over_r",  # smallest tyre-to-tyre gap along a side, / wheel radius
    "clearance_over_r",
    "rtg",
    "rocker_bogie",
    "n_wheels",
)


def cad_features(designs: Sequence[Design], cat: Catalog) -> np.ndarray:
    """Cheap layout-only features that predict CAD failures (no solids built); shape (n, len(CAD_FEATURES))."""
    rows = []
    for d in designs:
        g = layout(d, cat)
        r = max(g.wheel_radius_m, 1e-6)
        side = (g.track_width_m - g.wheel_width_m - g.body_width_m) / 2
        xs = sorted(g.wheel_x)
        gap = min((b - a for a, b in zip(xs, xs[1:])), default=10 * r) - 2 * r
        rows.append(
            [
                side / r,
                (g.clearance_m - 2 * r) / r,
                gap / r,
                g.clearance_m / r,
                float(g.power_kind == "rtg"),
                float(g.suspension_kind == "rocker_bogie"),
                float(len(xs)),
            ]
        )
    return np.array(rows, float).reshape(len(rows), len(CAD_FEATURES))


@dataclass
class LearnedCadFilter:
    """Logistic P(CAD feasible | layout features), fitted to exact CAD verdicts.

    A cheap screen: it builds no solids, so it can rank a large guided pool before the exact
    check. ``threshold`` trades rejected good designs against admitted bad ones.
    """

    threshold: float = 0.5
    model: FidelityCorrection = field(default_factory=lambda: FidelityCorrection(l2=1.0))

    def fit(self, designs: Sequence[Design], cat: Catalog, passed: Sequence[bool]) -> LearnedCadFilter:
        """Add CAD verdicts for ``designs`` and refit."""
        self.model.update(cad_features(designs, cat), np.asarray(passed, float))
        return self

    def p_feasible(self, designs: Sequence[Design], cat: Catalog) -> np.ndarray:
        """Predicted probability each design passes the CAD checks."""
        return self.model.p_pass(cad_features(designs, cat))

    def __call__(self, designs: list[Design], cat: Catalog) -> np.ndarray:
        """True per design whose predicted feasibility is at least ``threshold``."""
        return self.p_feasible(designs, cat) >= self.threshold


__all__ = [
    "CAD_FEATURES",
    "CadFeasibilityFilter",
    "DesignReport",
    "LearnedCadFilter",
    "PipelineReport",
    "cad_available",
    "cad_check",
    "cad_features",
    "drive_check",
    "export_cad",
    "export_glb",
    "mujoco_available",
    "run_pipeline",
]
