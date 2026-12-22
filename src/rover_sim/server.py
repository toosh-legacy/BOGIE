"""`rover-sim serve`: a small local HTTP server for the web app's live mission runs.

Standard library only (`http.server`), bound to the loopback interface. Endpoints:

    GET  /api/health                     {"ok": true, "ready": bool, "surrogate": bool, "notes": [...]}
    GET  /api/missions                   missions with their terrain suspects (`sim.terrain_classes`)
    POST /api/runs                       {"mission", "seed"?, "max_iter"? (<= 10), "n_seeds"?, "drives"?}
                                         starts a run (`search.run_loop`) in the background -> {"id"}
    GET  /api/runs                       saved runs, iterations and surrogate-vs-critic win counts;
                                         filters: mission, suspect, part + used=true|false, mode,
                                         proposer_won=surrogate|critic|tie, changes=single|multi
    GET  /api/runs/<id>                  one run with its iterations (no trajectories)
    GET  /api/runs/<id>/stream           Server-Sent Events: header, iteration (one per round, as
                                         simulated), summary, drive (one per MuJoCo trajectory),
                                         done | error. A finished run replays from the database.
    GET  /api/runs/<id>/drive/<idx>/<role>   one stored trajectory
    GET  /api/runs/<id>/schematic/<idx>/<role>   side and top schematic SVGs of that design
    GET  /api/iterate?...                the older Design Studio stream (`viz.studio.stream_scenario`)

Runs are written to SQLite (`data.run_store`, runs/studio.sqlite) as they progress; status goes
searching -> recording (MuJoCo drives, recorded in parallel on a shared process pool) -> done,
and runs a stopped server left unfinished are marked incomplete at the next start. There is
no authentication, so the server refuses to bind anything but a loopback address, and it only
answers cross-origin requests from localhost pages (the Vite dev / preview servers).
"""

from __future__ import annotations

import ipaddress
import json
import multiprocessing
import random
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from rover_sim.paths import CATALOG_DIR

_LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
MAX_STEPS = 20
MAX_RUN_ITER = 10
MAX_BODY = 4096
FILTERS = ("mission", "suspect", "part", "used", "mode", "proposer_won", "changes", "status", "run_id")


class _Job:
    """Events of one run in progress, for any number of stream readers."""

    def __init__(self):
        self.events: list[tuple[str, dict]] = []
        self.finished = False
        self.cond = threading.Condition()

    def push(self, kind: str, obj: dict, final: bool = False) -> None:
        with self.cond:
            self.events.append((kind, obj))
            self.finished = self.finished or final
            self.cond.notify_all()


class _State:
    """Catalog, models and the run store, loaded once on first use."""

    def __init__(self, load_models: bool = True, db_path: Path | str | None = None, drives: bool = True):
        self._lock = threading.Lock()
        self._cat = self._models = None
        self.load_models = load_models
        self.drives = drives
        self.db_path = db_path
        self._store = None
        self.jobs: dict[str, _Job] = {}
        self._suspects: dict[str, list[dict]] = {}
        self._pool = None

    @property
    def pool(self):
        """Process pool for MuJoCo drive recording, shared by all runs (None: stream_run's threads)."""
        if not self.drives:
            return None
        with self._lock:
            if self._pool is None:
                from concurrent.futures import ProcessPoolExecutor

                from rover_sim.viz.studio import default_drive_workers, exit_with_parent

                try:
                    self._pool = ProcessPoolExecutor(
                        default_drive_workers(),
                        mp_context=multiprocessing.get_context("spawn"),
                        initializer=exit_with_parent,
                    )
                except (OSError, ValueError, NotImplementedError):  # pragma: no cover - no subprocesses here
                    self._pool = False
            return self._pool or None

    def warm(self) -> None:
        """Load catalog and models, and start the drive workers (they import MuJoCo once)."""
        self.get()
        pool = self.pool
        if pool is not None:
            from rover_sim.viz.studio import warm_worker

            try:
                for f in [pool.submit(warm_worker) for _ in range(pool._max_workers)]:
                    f.result(timeout=120)
            except Exception:  # noqa: BLE001 - runs fall back to threads if the pool is unusable
                with self._lock:
                    self._pool = False

    def close(self) -> None:
        """Stop the drive workers."""
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def get(self):
        """(catalog, StudioModels)."""
        with self._lock:
            if self._cat is None:
                from rover_sim.catalog.experiment import experiment_catalog
                from rover_sim.search.iterate import StudioModels, load_models

                self._cat = experiment_catalog()
                self._models = load_models(self._cat) if self.load_models else StudioModels(notes=["models disabled"])
            return self._cat, self._models

    @property
    def store(self):
        """The run store (opened on first use)."""
        with self._lock:
            if self._store is None:
                from rover_sim.data.run_store import DEFAULT_DB, RunStore

                self._store = RunStore(self.db_path or DEFAULT_DB)
            return self._store

    def suspects(self, mission_id: str) -> list[dict]:
        """Terrain suspects of a mission (seed 0), cached and mirrored into the store."""
        if mission_id not in self._suspects:
            from rover_sim.catalog.mission import load_mission
            from rover_sim.sim.terrain_classes import suspects

            self._suspects[mission_id] = suspects(load_mission(mission_id))
            self.store.set_suspects(mission_id, self._suspects[mission_id])
        return self._suspects[mission_id]

    def start_run(self, mission_id: str, seed: int, max_iter: int, n_seeds: int, drives: bool) -> str:
        """Create the run row and simulate it on a background thread."""
        from rover_sim.sim.simulator import SCORE_VERSION

        cat, _ = self.get()
        self.suspects(mission_id)
        rid = self.store.create_run(mission_id, seed, max_iter, n_seeds, cat.version, SCORE_VERSION)
        job = _Job()
        self.jobs[rid] = job
        for old in [k for k, j in self.jobs.items() if j.finished][:-8]:  # keep a few finished jobs in memory
            self.jobs.pop(old, None)
        threading.Thread(
            target=self._run, args=(rid, job, mission_id, seed, max_iter, n_seeds, drives), daemon=True
        ).start()
        return rid

    def _run(self, rid: str, job: _Job, mission_id: str, seed: int, max_iter: int, n_seeds: int, drives: bool):
        try:
            cat, models = self.get()
            execute_run(
                self.store, rid, mission_id, cat, models, seed, max_iter, n_seeds, drives, job.push, pool=self.pool
            )
        except Exception as e:  # noqa: BLE001 - report to the page (execute_run marked the run failed)
            job.push("error", {"error": f"{type(e).__name__}: {e}"}, final=True)
            return
        with job.cond:
            job.finished = True
            job.cond.notify_all()


def execute_run(
    store,
    rid: str,
    mission_id: str,
    cat,
    models,
    seed: int,
    max_iter: int,
    n_seeds: int,
    drives: bool,
    emit=None,
    pool=None,
) -> None:
    """Run `viz.studio.stream_run` and persist every event to `store` under run `rid`.

    Status: 'searching' until the summary, then 'recording' while drives are recorded, and
    'done' only after the last drive is stored. emit(kind, obj): optional callback per event
    (the server's live stream); pool: executor for the drives."""
    from rover_sim.catalog.mission import load_mission
    from rover_sim.viz.studio import stream_run

    try:
        events = stream_run(load_mission(mission_id), cat, models, seed, max_iter, n_seeds, drives, pool=pool)
        for kind, obj in events:
            if kind == "header":
                obj = {**obj, "run_id": rid}
                store.set_header(rid, obj)
            elif kind == "iteration":
                store.add_iteration(rid, obj)
            elif kind == "drive":
                store.set_drive(rid, obj["idx"], obj["role"], obj["drive"])
            elif kind == "summary":
                store.finish_search(rid, obj, recording=drives)
            elif kind == "done":
                store.finish_run(rid, obj)
            if emit is not None:
                emit(kind, obj)
    except Exception as e:
        store.finish_run(rid, error=f"{type(e).__name__}: {e}")
        raise


def _missions() -> list[dict]:
    import yaml

    out = []
    for p in sorted((CATALOG_DIR / "missions").glob("*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        out.append(
            {
                "id": raw.get("id", p.stem),
                "name": raw.get("name", p.stem),
                "body": raw.get("body_ref") or raw.get("body", ""),
                "distance_m": (raw.get("terrain") or {}).get("distance_m"),
            }
        )
    return out


def replay_events(run: dict, store) -> list[tuple[str, dict]]:
    """A finished run from the store as the same events a live stream sends."""
    ev: list[tuple[str, dict]] = [("header", run["header"] or {"run_id": run["id"]})]
    for it in run["iterations"]:
        ev.append(("iteration", it))
    final = {
        "done": True,
        "stop_reason": run["stop_reason"],
        "n_iterations": run["n_iterations"],
        "best_score": run["best_score"],
        "best_design_hash": run["best_design_hash"],
        "best_mode": run["best_mode"],
    }
    ev.append(("summary", final))
    for it in run["iterations"]:
        for e in it["entries"]:
            if e.get("has_drive"):
                ev.append(
                    (
                        "drive",
                        {
                            "idx": it["idx"],
                            "role": e["role"],
                            "drive": store.get_drive(run["id"], it["idx"], e["role"]),
                        },
                    )
                )
    ev.append(("error", {"error": run["error"]}) if run["status"] == "error" else ("done", final))
    return ev


def make_handler(state: _State):
    """Request handler class bound to `state`."""
    from rover_sim.search.iterate import SCENARIOS

    class Handler(BaseHTTPRequestHandler):
        server_version = "rover-sim"

        def log_message(self, fmt, *args):  # quieter than the default stderr line per request
            pass

        def _cors(self) -> None:
            origin = self.headers.get("Origin", "")
            if _LOCAL_ORIGIN.match(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")

        def _json(self, obj, code: int = 200) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _sse_head(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()

        def _event(self, name: str, data) -> None:
            self.wfile.write(f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode())
            self.wfile.flush()

        def do_OPTIONS(self):  # noqa: N802 - CORS preflight, localhost pages only
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
            self.end_headers()

        def do_POST(self):  # noqa: N802 - http.server naming
            u = urlparse(self.path)
            if u.path != "/api/runs":
                return self._json({"error": "not found"}, 404)
            origin = self.headers.get("Origin")
            if origin and not _LOCAL_ORIGIN.match(origin):
                return self._json({"error": "forbidden origin"}, 403)
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._json({"error": "body too large"}, 413)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                mid = str(body.get("mission", ""))
                seed = int(body["seed"]) if body.get("seed") is not None else random.randrange(10_000)
                max_iter = max(1, min(int(body.get("max_iter", MAX_RUN_ITER)), MAX_RUN_ITER))
                n_seeds = max(1, min(int(body.get("n_seeds", 3)), 5))
                drives = bool(body.get("drives", True)) and state.drives
            except (ValueError, TypeError, AttributeError):
                return self._json({"error": "body must be JSON: mission, seed, max_iter, n_seeds"}, 400)
            if mid not in {m["id"] for m in _missions()}:
                return self._json({"error": f"unknown mission {mid!r}"}, 400)
            rid = state.start_run(mid, seed, max_iter, n_seeds, drives)
            return self._json({"id": rid, "seed": seed}, 201)

        def do_GET(self):  # noqa: N802 - http.server naming
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            parts = [p for p in u.path.split("/") if p]
            if u.path == "/api/health":  # never blocks on model loading: the page probes with a short timeout
                models = state._models
                if models is None:
                    return self._json({"ok": True, "ready": False})
                return self._json(
                    {"ok": True, "ready": True, "surrogate": models.ensemble is not None, "notes": models.notes}
                )
            if u.path == "/api/missions":
                ms = [{**m, "suspects": state.suspects(m["id"])} for m in _missions()]
                return self._json({"missions": ms, "scenarios": SCENARIOS})
            if u.path == "/api/iterate":
                return self._iterate(q)
            if parts[:2] == ["api", "runs"]:
                if len(parts) == 2:
                    f = {k: q[k] for k in FILTERS if q.get(k)}
                    st = state.store
                    return self._json(
                        {"runs": st.list_runs(**f), "iterations": st.query_iterations(**f), "stats": st.win_stats(**f)}
                    )
                rid = parts[2]
                if len(parts) == 3:
                    run = state.store.get_run(rid)
                    return self._json(run) if run else self._json({"error": "no such run"}, 404)
                if len(parts) == 4 and parts[3] == "stream":
                    return self._stream(rid)
                if len(parts) == 6 and parts[3] == "drive" and parts[4].isdigit():
                    dr = state.store.get_drive(rid, int(parts[4]), parts[5])
                    return self._json(dr) if dr else self._json({"error": "no drive"}, 404)
                if len(parts) == 6 and parts[3] == "schematic" and parts[4].isdigit():
                    return self._schematic(rid, int(parts[4]), parts[5])
            return self._json({"error": "not found"}, 404)

        def _schematic(self, rid: str, idx: int, role: str) -> None:
            from rover_sim.viz.studio import schematic_payload

            run = state.store.get_run(rid)
            it = next((x for x in (run or {}).get("iterations", []) if x["idx"] == idx), None)
            e = next((x for x in (it or {}).get("entries", []) if x["role"] == role), None)
            if e is None:
                return self._json({"error": "no such design"}, 404)
            cat, _ = state.get()
            return self._json({**schematic_payload(e["design"], cat), "hash": e["hash"]})

        def _stream(self, rid: str) -> None:
            job = state.jobs.get(rid)
            if job is None:
                run = state.store.get_run(rid)
                if run is None:
                    return self._json({"error": "no such run"}, 404)
                self._sse_head()
                try:
                    for kind, obj in replay_events(run, state.store):
                        self._event(kind, obj)
                except OSError:
                    return
                self.close_connection = True
                return
            self._sse_head()
            i = 0
            try:
                while True:
                    with job.cond:
                        while i >= len(job.events) and not job.finished:
                            job.cond.wait(timeout=15)
                            if i >= len(job.events) and not job.finished:
                                break  # keep-alive below
                        batch, done = job.events[i:], job.finished
                    if not batch and not done:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        continue
                    for kind, obj in batch:
                        self._event(kind, obj)
                    i += len(batch)
                    if done and i >= len(job.events):
                        break
            except OSError:
                return  # the page closed the stream
            self.close_connection = True

        def _iterate(self, q: dict) -> None:
            from rover_sim.catalog.mission import load_mission
            from rover_sim.viz.studio import stream_scenario

            known = {m["id"] for m in _missions()}
            mid, sc = q.get("mission", ""), q.get("scenario", "crippled")
            if mid not in known or sc not in SCENARIOS:
                return self._json({"error": f"unknown mission or scenario: {mid!r} {sc!r}"}, 400)
            try:
                steps = max(1, min(int(q.get("steps", 8)), MAX_STEPS))
                seed = int(q.get("seed", 0))
            except ValueError:
                return self._json({"error": "steps and seed must be integers"}, 400)
            drives = q.get("drives", "1") not in ("0", "false", "no")
            self._sse_head()
            try:
                cat, models = state.get()
                for kind, obj in stream_scenario(load_mission(mid), sc, cat, models, seed, steps, drives):
                    self._event(kind, obj)
                self._event("done", {"ok": True})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return  # the page closed the stream
            except Exception as e:  # noqa: BLE001 - report to the page instead of dropping the stream
                try:
                    self._event("error", {"error": f"{type(e).__name__}: {e}"})
                except OSError:
                    pass
            self.close_connection = True

    return Handler


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    load_models: bool = True,
    db_path: Path | str | None = None,
    drives: bool = True,
) -> ThreadingHTTPServer:
    """A configured server (not started). Refuses non-loopback hosts.

    db_path: the run database (default runs/studio.sqlite). drives=False never records MuJoCo
    trajectories (fast tests)."""
    if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError(f"refusing to bind {host}: the studio server has no auth, use 127.0.0.1")
    state = _State(load_models, db_path, drives)
    state.store.mark_incomplete()  # runs a previous server left searching / recording
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    srv.daemon_threads = True
    srv.state = state
    threading.Thread(target=state.warm, daemon=True).start()  # catalog, models, drive workers
    return srv


def serve(host: str = "127.0.0.1", port: int = 8765, db_path: Path | str | None = None) -> None:
    """Run the server until interrupted."""
    srv = make_server(host, port, db_path=db_path)
    print(f"rover-sim server on http://{host}:{srv.server_address[1]} (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        srv.state.close()


__all__ = ["make_server", "serve", "replay_events", "execute_run"]
