"""`rover-sim serve`: a small local HTTP server for the Design Studio's live mode.

Standard library only (`http.server`), bound to the loopback interface. Endpoints:

    GET /api/health                       {"ok": true, "proposers": [...]}
    GET /api/missions                     missions and studio scenarios
    GET /api/iterate?mission=ID&scenario=crippled|random&steps=8&seed=0&drives=1
                                          Server-Sent Events: one `header` event, one `step` event per
                                          design as it is simulated (with its MuJoCo drive when
                                          drives=1), then `done` (or `error`)

There is no authentication, so the server refuses to bind anything but a loopback address, and
it only answers cross-origin requests from localhost pages (the Vite dev / preview servers).
"""

from __future__ import annotations

import ipaddress
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from rover_sim.paths import CATALOG_DIR

_LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
MAX_STEPS = 20


class _State:
    """Catalog and models, loaded once on first use."""

    def __init__(self, load_models: bool = True):
        self._lock = threading.Lock()
        self._cat = self._models = None
        self.load_models = load_models

    def get(self):
        """(catalog, StudioModels)."""
        with self._lock:
            if self._cat is None:
                from rover_sim.catalog.experiment import experiment_catalog
                from rover_sim.search.iterate import StudioModels, load_models

                self._cat = experiment_catalog()
                self._models = load_models(self._cat) if self.load_models else StudioModels(notes=["models disabled"])
            return self._cat, self._models


def _missions() -> list[dict]:
    import yaml

    out = []
    for p in sorted((CATALOG_DIR / "missions").glob("*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        out.append({"id": raw.get("id", p.stem), "name": raw.get("name", p.stem), "body": raw.get("body_ref", "")})
    return out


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
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _event(self, name: str, data) -> None:
            self.wfile.write(f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode())
            self.wfile.flush()

        def do_GET(self):  # noqa: N802 - http.server naming
            u = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(u.query).items()}
            if u.path == "/api/health":
                return self._json({"ok": True, "proposers": state.get()[1].available, "notes": state.get()[1].notes})
            if u.path == "/api/missions":
                return self._json({"missions": _missions(), "scenarios": SCENARIOS})
            if u.path == "/api/iterate":
                return self._iterate(q)
            return self._json({"error": "not found"}, 404)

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
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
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


def make_server(host: str = "127.0.0.1", port: int = 8765, load_models: bool = True) -> ThreadingHTTPServer:
    """A configured server (not started). Refuses non-loopback hosts."""
    if host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError(f"refusing to bind {host}: the studio server has no auth, use 127.0.0.1")
    srv = ThreadingHTTPServer((host, port), make_handler(_State(load_models)))
    srv.daemon_threads = True
    return srv


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the server until interrupted."""
    srv = make_server(host, port)
    print(f"rover-sim studio server on http://{host}:{srv.server_address[1]} (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


__all__ = ["make_server", "serve"]
