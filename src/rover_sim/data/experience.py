"""Self-learning memory: append-only SQLite experience log (F5.1) and part credit stats (F5.2).

Every simulation is recorded with its design, mission, terrain seed, outcome
and the versions that produced it. The table is append-only, enforced by
triggers. A repeat of the same (design, mission, terrain seed, catalog
version, score version) is deduplicated; a change to any of those versions
makes it a new experience.
"""

from __future__ import annotations

import datetime as _dt
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import SLOTS, Catalog, none_part_id
from rover_sim.paths import RUNS_DIR
from rover_sim.sim.simulator import SCORE_VERSION, Result

DEFAULT_DB = RUNS_DIR / "experience.sqlite"

_PART_COLS = ", ".join(f"p_{s} TEXT NOT NULL" for s in SLOTS)
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS sims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    design_hash TEXT NOT NULL,
    mission_id TEXT NOT NULL,
    terrain_kind TEXT NOT NULL,
    terrain_seed INTEGER NOT NULL,
    catalog_version TEXT NOT NULL,
    score_version TEXT NOT NULL,
    run_id TEXT,
    created TEXT NOT NULL,
    design_json TEXT NOT NULL,
    {_PART_COLS},
    array_tilt_deg REAL NOT NULL,
    drive_speed_frac REAL NOT NULL,
    mode TEXT NOT NULL,
    score REAL NOT NULL,
    progress REAL NOT NULL,
    fail_x_m REAL,
    time_h REAL NOT NULL,
    energy_margin REAL NOT NULL,
    stability_margin_deg REAL NOT NULL,
    thermal_margin_w REAL NOT NULL,
    UNIQUE (design_hash, mission_id, terrain_seed, catalog_version, score_version)
);
CREATE INDEX IF NOT EXISTS sims_mission ON sims (mission_id, terrain_kind);
CREATE TRIGGER IF NOT EXISTS sims_no_update BEFORE UPDATE ON sims
BEGIN SELECT RAISE(ABORT, 'experience log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS sims_no_delete BEFORE DELETE ON sims
BEGIN SELECT RAISE(ABORT, 'experience log is append-only'); END;
"""


class ExperienceLog:
    """Append-only SQLite log of simulations, deduplicated on design, mission, seed and versions."""

    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def record(
        self,
        designs: list[Design],
        results: list[Result],
        mission: Mission,
        cat: Catalog,
        terrain_seed: int | None = None,
        run_id: str | None = None,
    ) -> int:
        """Insert outcomes; returns how many were new (duplicates are ignored)."""
        now = _dt.datetime.now().isoformat(timespec="seconds")
        cols = (
            [
                "design_hash",
                "mission_id",
                "terrain_kind",
                "terrain_seed",
                "catalog_version",
                "score_version",
                "run_id",
                "created",
                "design_json",
            ]
            + [f"p_{s}" for s in SLOTS]
            + [
                "array_tilt_deg",
                "drive_speed_frac",
                "mode",
                "score",
                "progress",
                "fail_x_m",
                "time_h",
                "energy_margin",
                "stability_margin_deg",
                "thermal_margin_w",
            ]
        )
        rows = []
        for d, r in zip(designs, results):
            ts = r.terrain_seed if terrain_seed is None else terrain_seed
            rows.append(
                [
                    d.hash,
                    mission.id,
                    mission.terrain.kind,
                    ts,
                    cat.version,
                    SCORE_VERSION,
                    run_id,
                    now,
                    d.model_dump_json(),
                ]
                + [d.parts[s] for s in SLOTS]
                + [
                    d.array_tilt_deg,
                    d.drive_speed_frac,
                    r.mode.value,
                    r.score,
                    r.progress,
                    r.fail_x_m,
                    r.time_h,
                    r.energy_margin,
                    r.stability_margin_deg,
                    r.thermal_margin_w,
                ]
            )
        before = self.count()
        with self.conn:
            self.conn.executemany(
                f"INSERT OR IGNORE INTO sims ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", rows
            )
        return self.count() - before

    def count(self) -> int:
        """Number of logged simulations."""
        return int(self.conn.execute("SELECT COUNT(*) FROM sims").fetchone()[0])

    def query(
        self,
        mission_id: str | None = None,
        terrain_kind: str | None = None,
        exclude_mission: str | None = None,
        exclude_terrain_kind: str | None = None,
    ) -> list[dict]:
        """Logged rows filtered by mission and terrain kind (include or exclude)."""
        where, args = [], []
        for col, val, op in (
            ("mission_id", mission_id, "="),
            ("terrain_kind", terrain_kind, "="),
            ("mission_id", exclude_mission, "!="),
            ("terrain_kind", exclude_terrain_kind, "!="),
        ):
            if val is not None:
                where.append(f"{col} {op} ?")
                args.append(val)
        sql = "SELECT * FROM sims" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id"
        return [dict(r) for r in self.conn.execute(sql, args)]

    def close(self) -> None:
        """Close the database connection."""
        self.conn.close()


# ----------------------------------------------------------------------------- F5.2


def _agg(rows: list[dict]) -> dict:
    n = len(rows)
    modes = Counter(r["mode"] for r in rows)
    return {
        "n": n,
        "success_rate": modes.get("SUCCESS", 0) / n,
        "mean_score": sum(r["score"] for r in rows) / n,
        "mean_energy_margin": sum(r["energy_margin"] for r in rows) / n,
        "mean_stability_margin_deg": sum(r["stability_margin_deg"] for r in rows) / n,
        "failure_modes": dict(modes),
    }


def credit_stats(rows: Iterable[dict], slots: tuple[str, ...] = SLOTS) -> dict[tuple[str, str, str], dict]:
    """Per (terrain_kind | 'all', slot, part_id): count, success rate, mean score and margins."""
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        for s in slots:
            for tk in (r["terrain_kind"], "all"):
                groups[(tk, s, r.get(f"p_{s}", none_part_id(s)))].append(r)  # pre-v2 rows lack new slots
    return {k: _agg(v) for k, v in groups.items()}


def pair_stats(rows: Iterable[dict], slots: tuple[str, ...] = SLOTS) -> dict[tuple, dict]:
    """Per (terrain_kind | 'all', (slot_a, part_a), (slot_b, part_b)) with slots in sorted order."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    ordered = tuple(sorted(slots))
    for r in rows:
        for a, b in combinations(ordered, 2):
            key = ((a, r.get(f"p_{a}", none_part_id(a))), (b, r.get(f"p_{b}", none_part_id(b))))
            for tk in (r["terrain_kind"], "all"):
                groups[(tk, *key)].append(r)
    return {k: _agg(v) for k, v in groups.items()}


def credit_report(rows: list[dict], cat: Catalog, terrain_kind: str = "all", top: int = 3, min_n: int = 5) -> str:
    """Plain-text report: best and worst parts per slot by success rate."""
    st = credit_stats(rows)
    lines = [f"Part credit report - terrain: {terrain_kind} - {len(rows)} simulations"]
    for s in SLOTS:
        items = [(pid, v) for (tk, sl, pid), v in st.items() if tk == terrain_kind and sl == s and v["n"] >= min_n]
        if not items:
            continue
        items.sort(key=lambda kv: (-kv[1]["success_rate"], -kv[1]["mean_score"]))
        lines.append(f"\n[{s}]")
        for pid, v in items[:top]:
            lines.append(f"  + {pid:28s} n={v['n']:4d} success={v['success_rate']:.2f} score={v['mean_score']:.3f}")
        for pid, v in items[-top:][::-1] if len(items) > top else []:
            worst = max(v["failure_modes"], key=v["failure_modes"].get)
            lines.append(f"  - {pid:28s} n={v['n']:4d} success={v['success_rate']:.2f} mostly {worst}")
    return "\n".join(lines)
