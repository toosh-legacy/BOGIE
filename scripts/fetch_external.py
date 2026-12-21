"""List or download the real-world datasets in catalog/external/manifest.yaml.

    python scripts/fetch_external.py                 # list ids, sizes, licences (no network)
    python scripts/fetch_external.py --check         # also HTTP HEAD each URL to confirm the size
    python scripts/fetch_external.py --ids mola_megdr_4ppd_topo --yes     # download (cached in runs/external/)

Nothing is downloaded without --yes. Downloads verify the manifest SHA-256 when one is given and
record the computed digest in runs/external/<id>/fetch.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rover_sim import external_data as ex  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", default="", help="comma-separated dataset ids (default: all)")
    p.add_argument("--check", action="store_true", help="HTTP HEAD each URL to confirm its size")
    p.add_argument("--yes", action="store_true", help="actually download the selected datasets")
    a = p.parse_args(argv)
    entries = ex.load_manifest()
    if a.ids:
        want = set(a.ids.split(","))
        unknown = want - {e.id for e in entries}
        if unknown:
            p.error(f"unknown ids: {sorted(unknown)}")
        entries = [e for e in entries if e.id in want]
    total = 0
    print(f"{'id':36s} {'size':>10s}  {'cached':6s}  licence / url")
    for e in entries:
        cached = (ex.CACHE / e.id / "fetch.json").exists()
        size = e.expected_size_bytes
        note = ""
        if a.check:
            try:
                live = ex.head_size(e.url)
                note = "  HEAD ok" if live == size else f"  HEAD says {live}"
            except Exception as err:  # noqa: BLE001
                note = f"  HEAD failed: {err}"
        total += 0 if cached else size
        print(f"{e.id:36s} {size / 1e6:8.1f}MB  {'yes' if cached else 'no':6s}  {e.license}{note}\n{'':58s}{e.url}")
    print(f"\nto download: {total / 1e6:.1f} MB")
    if not a.yes:
        print("nothing downloaded (pass --yes to download the listed datasets)")
        return 0
    for e in entries:
        path = ex.fetch(e, yes=True)
        print(f"{e.id}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
