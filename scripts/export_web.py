"""Export simulator, catalog and run data for the web app into web/public/data/."""
import sys

from rover_sim.webexport import export_all

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out = export_all(seed=seed)
    for f in sorted(out.glob("*.json")):
        print(f"{f.name:14s} {f.stat().st_size / 1024:8.1f} KB")
