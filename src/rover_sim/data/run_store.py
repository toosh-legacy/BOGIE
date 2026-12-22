"""SQLite store for mission runs (the web app's Logs view): runs/studio.sqlite, gitignored.

Tables (schema version in `schema_version`; `CREATE ... IF NOT EXISTS`, so opening an older
file adds what is missing):

    runs              one row per run: mission, seed, status (searching | recording | done |
                      error | incomplete; 'running' in older files), number
                      of iterations, stop reason, best score / design / mode, catalog and score
                      versions, and the run header (route, suspects, proposers) as JSON.
    iterations        one row per simulated design: (run_id, idx, role) with role start |
                      surrogate | critic; won (better of the round's two), kept (became the
                      current design); the design and the change (slot, old, new) as columns
                      for filtering (the first change; `changes` holds every change of a
                      multi-change proposal as JSON, `n_changes` their count, 0 for the start,
                      and `change_label` all of them joined by " · "); the surrogate prediction; the simulated outcome (mode,
                      mean score over seeds, distance, robust success, margins, failure segment
                      and the terrain classes there, comma-wrapped: ",rock_field,ice,"); the
                      rest of the record as JSON; the MuJoCo trajectory as zlib-compressed JSON.
    part_usage        (run_id, idx, role, slot, part_id) for "used / not used" part filters.
    mission_suspects  per mission, the terrain classes on its route and their share
                      (`sim.terrain_classes.suspects`).

`query_iterations` and `list_runs` take the same filters: mission, suspect (a terrain class
present where the design failed), part + used, mode, proposer_won (surrogate | critic | tie),
changes (single | multi).

Schema 2 added `iterations.changes` and `iterations.n_changes`; opening a version-1 file adds
the columns and fills them from each row's stored change.
Runs match when any of their iterations match.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
import zlib
from datetime import UTC, datetime
from pathlib import Path

from rover_sim.paths import RUNS_DIR

DEFAULT_DB = RUNS_DIR / "studio.sqlite"
SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    mission TEXT NOT NULL,
    seed INTEGER NOT NULL,
    max_iter INTEGER NOT NULL,
    n_seeds INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    n_iterations INTEGER NOT NULL DEFAULT 0,
    stop_reason TEXT,
    start_score REAL,
    best_score REAL,
    best_design_hash TEXT,
    best_mode TEXT,
    catalog_version TEXT,
    score_version TEXT,
    error TEXT,
    header TEXT
);
CREATE INDEX IF NOT EXISTS runs_mission ON runs (mission);
CREATE TABLE IF NOT EXISTS iterations (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    won INTEGER NOT NULL,
    kept INTEGER NOT NULL,
    source TEXT,
    design_hash TEXT NOT NULL,
    design TEXT NOT NULL,
    change_slot TEXT,
    change_old TEXT,
    change_new TEXT,
    change_label TEXT,
    changes TEXT,
    n_changes INTEGER NOT NULL DEFAULT 0,
    pred_mean REAL,
    pred_lo REAL,
    pred_hi REAL,
    p_success REAL,
    sim_mode TEXT NOT NULL,
    score REAL NOT NULL,
    distance_m REAL,
    robust_success INTEGER NOT NULL,
    energy_margin REAL,
    stability_margin_deg REAL,
    fail_seg INTEGER,
    fail_x_m REAL,
    fail_terrain TEXT NOT NULL DEFAULT '',
    payload TEXT NOT NULL,
    drive BLOB,
    PRIMARY KEY (run_id, idx, role)
);
CREATE TABLE IF NOT EXISTS part_usage (
    run_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    slot TEXT NOT NULL,
    part_id TEXT NOT NULL,
    PRIMARY KEY (run_id, idx, role, slot)
);
CREATE INDEX IF NOT EXISTS part_usage_part ON part_usage (part_id);
CREATE TABLE IF NOT EXISTS mission_suspects (
    mission TEXT NOT NULL,
    cls TEXT NOT NULL,
    label TEXT NOT NULL,
    share REAL NOT NULL,
    PRIMARY KEY (mission, cls)
);
"""

_RUN_COLS = (
    "id",
    "mission",
    "seed",
    "max_iter",
    "n_seeds",
    "created_at",
    "finished_at",
    "status",
    "n_iterations",
    "stop_reason",
    "start_score",
    "best_score",
    "best_design_hash",
    "best_mode",
    "catalog_version",
    "score_version",
    "error",
)
_ITER_COLS = (
    "run_id",
    "idx",
    "role",
    "won",
    "kept",
    "source",
    "design_hash",
    "change_slot",
    "change_old",
    "change_new",
    "change_label",
    "changes",
    "n_changes",
    "pred_mean",
    "pred_lo",
    "pred_hi",
    "p_success",
    "sim_mode",
    "score",
    "distance_m",
    "robust_success",
    "energy_margin",
    "stability_margin_deg",
    "fail_seg",
    "fail_x_m",
    "fail_terrain",
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def pack_drive(drive: dict | None) -> bytes | None:
    """zlib-compressed compact JSON (None stays None)."""
    return None if drive is None else zlib.compress(json.dumps(drive, separators=(",", ":")).encode(), 6)


def unpack_drive(blob: bytes | None) -> dict | None:
    """Inverse of `pack_drive`."""
    return None if blob is None else json.loads(zlib.decompress(blob))


class RunStore:
    """Thread-safe access to the run database (one connection, serialized by a lock)."""

    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.con = sqlite3.connect(str(path), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        with self._lock, self.con:
            self.con.execute("PRAGMA foreign_keys = ON")
            self.con.executescript(SCHEMA)
            if self.con.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0:
                self.con.execute("INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION,))
            self._migrate()

    def _migrate(self) -> None:
        """Version 1 -> 2: multi-change columns, filled from each row's single change."""
        cols = {r[1] for r in self.con.execute("PRAGMA table_info(iterations)")}
        if "changes" not in cols:
            self.con.execute("ALTER TABLE iterations ADD COLUMN changes TEXT")
        if "n_changes" not in cols:
            self.con.execute("ALTER TABLE iterations ADD COLUMN n_changes INTEGER NOT NULL DEFAULT 0")
        self.con.execute(
            "UPDATE iterations SET"
            " changes = CASE WHEN json_extract(payload, '$.change') IS NULL THEN '[]'"
            " ELSE json_array(json(json_extract(payload, '$.change'))) END,"
            " n_changes = CASE WHEN json_extract(payload, '$.change') IS NULL THEN 0 ELSE 1 END"
            " WHERE changes IS NULL"
        )
        if (self.con.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] or 0) < SCHEMA_VERSION:
            self.con.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))

    # ------------------------------------------------------------------ writes
    def create_run(
        self,
        mission: str,
        seed: int,
        max_iter: int,
        n_seeds: int,
        catalog_version: str = "",
        score_version: str = "",
        run_id: str | None = None,
    ) -> str:
        """Insert a run in status 'searching'; returns its id."""
        rid = run_id or f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        with self._lock, self.con:
            self.con.execute(
                "INSERT INTO runs (id, mission, seed, max_iter, n_seeds, created_at, status, catalog_version, score_version)"
                " VALUES (?, ?, ?, ?, ?, ?, 'searching', ?, ?)",
                (rid, mission, seed, max_iter, n_seeds, _now(), catalog_version, score_version),
            )
        return rid

    def set_header(self, run_id: str, header: dict) -> None:
        """Store the run header (route, suspects, proposers...)."""
        with self._lock, self.con:
            self.con.execute("UPDATE runs SET header = ? WHERE id = ?", (json.dumps(header), run_id))

    def add_iteration(self, run_id: str, rec: dict) -> None:
        """Store one iteration record from `search.run_loop.run_iterations` (all its entries)."""
        with self._lock, self.con:
            for e in rec["entries"]:
                ch, pr, sm = e.get("change") or {}, e.get("pred") or {}, e["sim"]
                chs = e.get("changes")
                if chs is None:
                    chs = [ch] if ch else []
                payload = {k: v for k, v in e.items() if k != "drive"}
                payload["winner"], payload["kept_role"] = rec.get("winner"), rec.get("kept")
                row = (
                    run_id,
                    rec["idx"],
                    e["role"],
                    int(bool(e.get("won"))),
                    int(bool(e.get("kept"))),
                    e.get("source"),
                    e["hash"],
                    json.dumps(e["design"]),
                    ch.get("slot") if ch.get("kind") == "part" else ch.get("name"),
                    None if not ch else str(ch.get("old")),
                    None if not ch else str(ch.get("new")),
                    e.get("label"),
                    json.dumps(chs, separators=(",", ":")),
                    len(chs),
                    pr.get("mean"),
                    pr.get("lo"),
                    pr.get("hi"),
                    pr.get("p_success"),
                    sm["mode"],
                    sm["score"],
                    sm.get("distance_m"),
                    int(bool(sm.get("robust_success"))),
                    sm.get("energy_margin"),
                    sm.get("stability_margin_deg"),
                    sm.get("fail_seg"),
                    sm.get("fail_x_m"),
                    "," + ",".join(sm.get("fail_terrain") or []) + "," if sm.get("fail_terrain") else "",
                    json.dumps(payload, separators=(",", ":")),
                    pack_drive(e.get("drive")),
                )
                self.con.execute(
                    "INSERT OR REPLACE INTO iterations (run_id, idx, role, won, kept, source, design_hash, design,"
                    " change_slot, change_old, change_new, change_label, changes, n_changes, pred_mean, pred_lo,"
                    " pred_hi, p_success, sim_mode, score, distance_m, robust_success, energy_margin,"
                    " stability_margin_deg, fail_seg, fail_x_m, fail_terrain, payload, drive)"
                    " VALUES (" + ",".join("?" * 29) + ")",
                    row,
                )
                self.con.executemany(
                    "INSERT OR REPLACE INTO part_usage VALUES (?, ?, ?, ?, ?)",
                    [(run_id, rec["idx"], e["role"], s, p) for s, p in e["design"]["parts"].items()],
                )
            n = rec["idx"]
            if n == 0:
                self.con.execute(
                    "UPDATE runs SET start_score = ?, best_score = ?, best_design_hash = ?, best_mode = ? WHERE id = ?",
                    (
                        rec["entries"][0]["sim"]["score"],
                        rec["entries"][0]["sim"]["score"],
                        rec["entries"][0]["hash"],
                        rec["entries"][0]["sim"]["mode"],
                        run_id,
                    ),
                )
            else:
                self.con.execute("UPDATE runs SET n_iterations = MAX(n_iterations, ?) WHERE id = ?", (n, run_id))

    def set_drive(self, run_id: str, idx: int, role: str, drive: dict | None) -> None:
        """Attach a recorded MuJoCo trajectory to an iteration row."""
        with self._lock, self.con:
            self.con.execute(
                "UPDATE iterations SET drive = ? WHERE run_id = ? AND idx = ? AND role = ?",
                (pack_drive(drive), run_id, idx, role),
            )

    def finish_search(self, run_id: str, done: dict, recording: bool) -> None:
        """The search has decided (the loop's final record): status 'recording' while its MuJoCo
        drives are still being recorded, else 'done'."""
        if not recording:
            return self.finish_run(run_id, done)
        with self._lock, self.con:
            self.con.execute(
                "UPDATE runs SET status = 'recording', n_iterations = ?, stop_reason = ?, best_score = ?,"
                " best_design_hash = ?, best_mode = ? WHERE id = ?",
                (
                    done.get("n_iterations", 0),
                    done.get("stop_reason"),
                    done.get("best_score"),
                    done.get("best_design_hash"),
                    done.get("best_mode"),
                    run_id,
                ),
            )

    def mark_incomplete(self) -> int:
        """Runs left searching / recording by a server that stopped: status 'incomplete'.
        Call once at server start (no run is in progress then). Returns how many."""
        with self._lock, self.con:
            cur = self.con.execute(
                "UPDATE runs SET status = 'incomplete', finished_at = COALESCE(finished_at, ?)"
                " WHERE status IN ('running', 'searching', 'recording')",
                (_now(),),
            )
            return cur.rowcount

    def finish_run(self, run_id: str, done: dict | None = None, error: str | None = None) -> None:
        """Mark a run done (with the loop's final record) or failed."""
        with self._lock, self.con:
            if error is not None:
                self.con.execute(
                    "UPDATE runs SET status = 'error', error = ?, finished_at = ? WHERE id = ?",
                    (error, _now(), run_id),
                )
                return
            d = done or {}
            self.con.execute(
                "UPDATE runs SET status = 'done', finished_at = ?, n_iterations = ?, stop_reason = ?, best_score = ?,"
                " best_design_hash = ?, best_mode = ? WHERE id = ?",
                (
                    _now(),
                    d.get("n_iterations", 0),
                    d.get("stop_reason"),
                    d.get("best_score"),
                    d.get("best_design_hash"),
                    d.get("best_mode"),
                    run_id,
                ),
            )

    def set_suspects(self, mission: str, rows: list[dict]) -> None:
        """Replace a mission's terrain suspects."""
        with self._lock, self.con:
            self.con.execute("DELETE FROM mission_suspects WHERE mission = ?", (mission,))
            self.con.executemany(
                "INSERT INTO mission_suspects VALUES (?, ?, ?, ?)",
                [(mission, r["cls"], r["label"], r["share"]) for r in rows],
            )

    def delete_run(self, run_id: str) -> None:
        """Remove a run and its rows."""
        with self._lock, self.con:
            for t in ("part_usage", "iterations"):
                self.con.execute(f"DELETE FROM {t} WHERE run_id = ?", (run_id,))  # noqa: S608 - fixed names
            self.con.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    # ------------------------------------------------------------------ reads
    def suspects(self, mission: str | None = None) -> dict[str, list[dict]]:
        """{mission: [{cls, label, share}, ...]} (largest share first)."""
        q, a = "SELECT * FROM mission_suspects", ()
        if mission:
            q, a = q + " WHERE mission = ?", (mission,)
        out: dict[str, list[dict]] = {}
        with self._lock:
            for r in self.con.execute(q + " ORDER BY mission, share DESC", a):
                out.setdefault(r["mission"], []).append({"cls": r["cls"], "label": r["label"], "share": r["share"]})
        return out

    @staticmethod
    def _where(f: dict) -> tuple[str, list]:
        w, a = ["1=1"], []
        if f.get("mission"):
            w.append("r.mission = ?")
            a.append(f["mission"])
        if f.get("run_id"):
            w.append("i.run_id = ?")
            a.append(f["run_id"])
        if f.get("suspect"):
            w.append("i.fail_terrain LIKE ?")
            a.append(f"%,{f['suspect']},%")
        if f.get("mode"):
            w.append("i.sim_mode = ?")
            a.append(f["mode"])
        if f.get("proposer_won"):
            pw = f["proposer_won"]
            if pw == "tie":
                w.append("i.idx > 0 AND json_extract(i.payload, '$.winner') = 'tie'")
            else:
                w.append("i.role = ? AND i.won = 1")
                a.append(pw)
        if f.get("changes") in ("single", "multi"):
            w.append("i.n_changes = 1" if f["changes"] == "single" else "i.n_changes >= 2")
        if f.get("part"):
            used = str(f.get("used", "true")).lower() not in ("0", "false", "no")
            sub = "SELECT 1 FROM part_usage u WHERE u.run_id = i.run_id AND u.idx = i.idx AND u.role = i.role AND u.part_id = ?"
            w.append(("EXISTS " if used else "NOT EXISTS ") + f"({sub})")
            a.append(f["part"])
        return " AND ".join(w), a

    def query_iterations(self, limit: int = 2000, **filters) -> list[dict]:
        """Iteration rows (no trajectories) matching the filters, newest run first."""
        w, a = self._where(filters)
        cols = ", ".join(f"i.{c}" for c in _ITER_COLS)
        q = (
            f"SELECT {cols}, i.design, i.drive IS NOT NULL AS has_drive, r.mission, r.seed FROM iterations i"
            f" JOIN runs r ON r.id = i.run_id WHERE {w} ORDER BY r.created_at DESC, i.run_id, i.idx, i.role LIMIT ?"
        )
        with self._lock:
            rows = self.con.execute(q, (*a, int(limit))).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["design"] = json.loads(d["design"])
            d["changes"] = json.loads(d["changes"] or "[]")
            d["fail_terrain"] = [x for x in (d["fail_terrain"] or "").split(",") if x]
            for k in ("won", "kept", "robust_success", "has_drive"):
                d[k] = bool(d[k])
            out.append(d)
        return out

    def list_runs(self, **filters) -> list[dict]:
        """Runs (newest first); with iteration filters, only runs with a matching iteration."""
        iter_f = {k: v for k, v in filters.items() if k in ("suspect", "mode", "proposer_won", "part", "changes") and v}
        a: list = []
        q = f"SELECT {', '.join('r.' + c for c in _RUN_COLS)} FROM runs r WHERE 1=1"
        if filters.get("mission"):
            q += " AND r.mission = ?"
            a.append(filters["mission"])
        if iter_f:
            w, wa = self._where({**iter_f, "used": filters.get("used", "true")})
            q += f" AND EXISTS (SELECT 1 FROM iterations i WHERE i.run_id = r.id AND {w})"
            a += wa
        if filters.get("status"):
            q += " AND r.status = ?"
            a.append(filters["status"])
        with self._lock:
            return [dict(r) for r in self.con.execute(q + " ORDER BY r.created_at DESC, r.id DESC", a)]

    def win_stats(self, **filters) -> dict:
        """Round winners among iterations >= 1 matching the filters."""
        rows = [r for r in self.query_iterations(limit=100_000, **filters) if r["idx"] > 0]
        rounds = {(r["run_id"], r["idx"]) for r in rows}
        won = {"surrogate": 0, "critic": 0}
        for r in rows:
            if r["won"] and r["role"] in won:
                won[r["role"]] += 1
        kept = sum(1 for r in rows if r["kept"])
        return {"rounds": len(rounds), **won, "tie": len(rounds) - won["surrogate"] - won["critic"], "kept": kept}

    def get_run(self, run_id: str) -> dict | None:
        """A run with its header and its iterations grouped by idx (no trajectories)."""
        with self._lock:
            r = self.con.execute(f"SELECT {', '.join(_RUN_COLS)}, header FROM runs WHERE id = ?", (run_id,)).fetchone()
            if r is None:
                return None
            rows = self.con.execute(
                "SELECT idx, role, payload, drive IS NOT NULL AS has_drive FROM iterations WHERE run_id = ?"
                " ORDER BY idx, CASE role WHEN 'start' THEN 0 WHEN 'surrogate' THEN 1 ELSE 2 END",
                (run_id,),
            ).fetchall()
        run = dict(r)
        run["header"] = json.loads(run["header"]) if run["header"] else None
        its: dict[int, dict] = {}
        for x in rows:
            e = json.loads(x["payload"])
            e["has_drive"] = bool(x["has_drive"])
            it = its.setdefault(x["idx"], {"idx": x["idx"], "entries": [], "winner": e.pop("winner", None)})
            it["kept"] = e.pop("kept_role", None)
            e.pop("winner", None)
            it["entries"].append(e)
        run["iterations"] = [its[k] for k in sorted(its)]
        return run

    def get_drive(self, run_id: str, idx: int, role: str) -> dict | None:
        """The stored trajectory for one iteration entry."""
        with self._lock:
            r = self.con.execute(
                "SELECT drive FROM iterations WHERE run_id = ? AND idx = ? AND role = ?", (run_id, idx, role)
            ).fetchone()
        return unpack_drive(r["drive"]) if r else None

    def close(self) -> None:
        """Close the connection."""
        with self._lock:
            self.con.close()


def decimate_drive(drive: dict, stride: int = 2) -> dict:
    """Every `stride`-th frame of a trajectory (the last frame always kept)."""
    if stride <= 1 or not drive.get("t"):
        return drive
    n = len(drive["t"])
    keep = list(range(0, n, stride))
    if keep[-1] != n - 1:
        keep.append(n - 1)
    return {**drive, **{k: [drive[k][i] for i in keep] for k in ("t", "pose", "q")}}


def export_snapshot(
    store: RunStore, out_dir: Path | str, missions: list[dict], stride: int = 2, schematic=None
) -> dict:
    """Write a read-only copy of the store for the static site:

        index.json                      missions (with suspects), runs, iteration rows
        runs/<id>.json                  one run with its iterations (as `get_run`)
        drives/<id>/<idx>-<role>.json   trajectories, every `stride`-th frame
        schematics/<hash>.json          schematics per distinct design, when
                                        `schematic(design_json, kept) -> dict` is given (the
                                        caller adds the plan view for kept designs only)

    Returns {"files": n, "bytes": total}."""
    out = Path(out_dir)
    if out.exists():
        import shutil

        shutil.rmtree(out)
    files = total = 0

    def dump(path: Path, obj) -> None:
        nonlocal files, total
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
        files, total = files + 1, total + path.stat().st_size

    runs = store.list_runs(status="done")
    designs: dict[str, tuple[dict, bool]] = {}
    for r in runs:
        run = store.get_run(r["id"])
        dump(out / "runs" / f"{r['id']}.json", run)
        for it in run["iterations"]:
            for e in it["entries"]:
                d0, k0 = designs.get(e["hash"], (e["design"], False))
                designs[e["hash"]] = (d0, k0 or bool(e.get("kept")))
                if e.get("has_drive"):
                    dr = store.get_drive(r["id"], it["idx"], e["role"])
                    dump(out / "drives" / r["id"] / f"{it['idx']}-{e['role']}.json", decimate_drive(dr, stride))
    if schematic is not None:
        for h, (d, kept) in designs.items():
            dump(out / "schematics" / f"{h}.json", {**schematic(d, kept), "hash": h})
    ids = {r["id"] for r in runs}
    rows = [x for x in store.query_iterations(limit=100_000) if x["run_id"] in ids]
    dump(out / "index.json", {"generated": _now(), "missions": missions, "runs": runs, "iterations": rows})
    return {"files": files, "bytes": total}


__all__ = [
    "export_snapshot",
    "decimate_drive",
    "RunStore",
    "DEFAULT_DB",
    "SCHEMA_VERSION",
    "pack_drive",
    "unpack_drive",
]
