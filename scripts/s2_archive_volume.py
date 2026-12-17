"""Volume of the Sentinel-2 L2A archive over the study area, for the C1 cost comparison.

Counts the L2A products (.SAFE) of the 44 MGRS tiles of the AEF manifest for 2019-2025 in the
Copernicus Data Space Ecosystem catalogue (OData, no login) and sums their sizes. Products
reprocessed under several baselines are counted once (newest baseline kept). The AEF tile names
follow the MGRS grid, so the same names select the Sentinel-2 tiles.

    uv run python scripts/s2_archive_volume.py --manifest data/results/aef_manifest.json \
        --out data/results/C1_G/s2_archive.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ODATA = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
# S2A_MSIL2A_20200125T103321_N0500_R108_T30NWN_20230428T120641.SAFE
NAME = re.compile(r"^(S2[ABC])_MSIL2A_(\d{8}T\d{6})_N(\d{4})_R(\d{3})_T(\w{5})_(\d{8}T\d{6})")


def query(tile: str, year: int) -> list[dict]:
    flt = (
        "Collection/Name eq 'SENTINEL-2' and contains(Name,'MSIL2A') "
        f"and contains(Name,'_T{tile}_') "
        f"and ContentDate/Start ge {year}-01-01T00:00:00.000Z "
        f"and ContentDate/Start lt {year + 1}-01-01T00:00:00.000Z"
    )
    out: list[dict] = []
    skip = 0
    while True:
        q = urllib.parse.urlencode({"$filter": flt, "$top": 1000, "$skip": skip})
        with urllib.request.urlopen(f"{ODATA}?{q}", timeout=120) as r:
            page = json.load(r)["value"]
        out += [{"name": v["Name"], "bytes": int(v["ContentLength"])} for v in page]
        if len(page) < 1000:
            return out
        skip += 1000


def dedupe(products: list[dict]) -> list[dict]:
    """One product per acquisition (mission, sensing time, orbit, tile): newest baseline."""
    best: dict[tuple, tuple] = {}
    for p in products:
        m = NAME.match(p["name"])
        if not m:
            raise SystemExit(f"unexpected product name {p['name']}")
        key = (m[1], m[2], m[4], m[5])
        rank = (m[3], m[6])
        if key not in best or rank > best[key][0]:
            best[key] = (rank, p)
    return [v[1] for v in best.values()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    summ = json.loads(a.manifest.read_text())["summary"]
    tiles = sorted(summ["years_per_tile"])
    years = summ["years"]
    per: dict[str, dict] = {}
    n_raw = n = total = 0
    for t in tiles:
        for y in years:
            raw = query(t, y)
            ok = dedupe(raw)
            b = sum(p["bytes"] for p in ok)
            per[f"{t}_{y}"] = {"n_products": len(ok), "n_listed": len(raw), "bytes": b}
            n_raw += len(raw)
            n += len(ok)
            total += b
            print(f"{t} {y}: {len(ok)} products ({len(raw)} listed), {b / 1e9:.1f} GB", flush=True)
            time.sleep(0.2)
    doc = {
        "what": "Sentinel-2 L2A products (.SAFE) of the study-area tiles, one per acquisition",
        "source": ODATA,
        "queried": datetime.now(UTC).isoformat(timespec="seconds"),
        "manifest": str(a.manifest),
        "tiles": tiles,
        "years": years,
        "n_listed": n_raw,
        "n_products": n,
        "bytes": total,
        "per_tile_year": per,
    }
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{n} products ({n_raw} listed), {total / 1e12:.2f} TB -> {a.out}")


if __name__ == "__main__":
    main()
