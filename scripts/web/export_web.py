"""Export simulator, catalog and run data for the web app into web/public/data/.

Top level: catalog, runs, repairs, missions.json (index). Per mission:
missions/<id>/{mission,terrain,gallery}.json.
"""
import sys

from rover_sim.viz.webexport import export_all

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out = export_all(seed=seed)
    for f in sorted(out.rglob("*.json")):
        print(f"{f.relative_to(out).as_posix():42s} {f.stat().st_size / 1024:8.1f} KB")
