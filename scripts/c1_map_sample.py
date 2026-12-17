"""C1: map timing from memory on sample tiles, for the cost table.

The full-AOI map jobs (scripts/c2_maps.py) read the embeddings from the network share and
spend most of their time waiting for it, so their wall-clock measures the share, not the
pipeline. This script summarises short map runs of the same jobs (same model, window,
--n-jobs and --read-threads) on a few tiles, each run twice: the first run reads from the
share, the second from the page cache (memory). paper_tables_v2.py scales the per-pixel time
of the memory runs to the full maps and checks the method on the share runs, which must
scale to the measured full-map time.

Layout of the input folder: one folder per run, <product>_<tile>_<share|memory>[_<note>],
holding the run's cost_log.json, manifest.json and run.log. Runs with a note (e.g. a
read-thread variant) are listed but left out of the totals.

    uv run python scripts/c1_map_sample.py --runs data/results/C1_G/map_sample \
        --out data/results/C1_G/map_sample.json
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path

RUN = re.compile(
    r"^(?P<product>[a-z]+)_(?P<tile>\d\d[A-Z]{3})_(?P<source>share|memory)(?:_(?P<note>\w+))?$"
)
KEYS = ("embedding", "job", "config_key", "head", "input", "model_path", "n_jobs", "read_threads")


def _sum_or_none(xs) -> float | None:
    """Sum, or None when any run lacks the counter (the AEF reader counts neither)."""
    xs = list(xs)
    return None if any(x is None for x in xs) else sum(xs)


def run_entry(d: Path) -> dict:
    m = RUN.match(d.name)
    if not m:
        raise SystemExit(f"{d}: folder name is not <product>_<tile>_<share|memory>[_<note>]")
    cost = json.loads((d / "cost_log.json").read_text())
    man = json.loads((d / "manifest.json").read_text())
    pred = [s for s in cost["stages"] if s["name"].startswith("predict:")]
    if len(pred) != 1 or pred[0]["counters"]["tile"] != m["tile"]:
        raise SystemExit(f"{d}: expected one predict stage for {m['tile']}")
    # AEF map manifests carry no "embedding" key (c2_maps' default product) and no read_threads
    emb = man.get("embedding", "aef")
    if emb != m["product"]:
        raise SystemExit(f"{d}: manifest embedding {emb} is not {m['product']}")
    c = pred[0]["counters"]
    return {
        "run": d.name,
        **m.groupdict(),
        # only AEF manifests may lack keys (no "embedding", no read_threads); others need them all
        **{
            k: (man.get(k, "aef" if k == "embedding" else None) if emb == "aef" else man[k])
            for k in KEYS
        },
        "host": cost["host"],
        "cpu_count": cost["cpu_count"],
        "wall_s": cost["totals"]["wall_s"],
        "cpu_s": cost["totals"]["cpu_s"],
        "peak_rss_mib": cost["totals"]["peak_rss_mib"],
        "n_pixels": pred[0]["n_pixels"],
        "bytes_read": c.get("bytes_read"),  # not counted by the AEF reader
        "read_s": c["read_s"],
        "wait_s": c.get("wait_s"),
        "predict_s": c["predict_s"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = [run_entry(d) for d in sorted(a.runs.iterdir()) if d.is_dir()]
    products: dict[str, dict] = {}
    for p in sorted({r["product"] for r in runs}):
        main_runs = [r for r in runs if r["product"] == p and r["note"] is None]
        tiles = sorted({r["tile"] for r in main_runs})
        for t in tiles:
            got = sorted(r["source"] for r in main_runs if r["tile"] == t)
            if got != ["memory", "share"]:
                raise SystemExit(f"{p} {t}: need one share and one memory run, got {got}")
        settings = {k: sorted({str(r[k]) for r in main_runs}) for k in (*KEYS, "host")}
        if any(len(v) != 1 for v in settings.values()):
            raise SystemExit(f"{p}: the runs differ in {settings}")
        tot = {}
        for s in ("share", "memory"):
            rs = [r for r in main_runs if r["source"] == s]
            wall = sum(r["wall_s"] for r in rs)
            px = sum(r["n_pixels"] for r in rs)
            tot[s] = {
                "wall_s": wall,
                "n_pixels": px,
                "s_per_gpx": wall / px * 1e9,
                "wait_s": _sum_or_none(r["wait_s"] for r in rs),
                "bytes_read": _sum_or_none(r["bytes_read"] for r in rs),
            }
        products[p] = {
            "tiles": tiles,
            "settings": {k: v[0] for k, v in settings.items()},
            "totals": tot,
        }
        print(
            f"{p}: {len(tiles)} tiles, share {tot['share']['s_per_gpx']:.0f} s/Gpx, "
            f"memory {tot['memory']['s_per_gpx']:.0f} s/Gpx"
        )
    doc = {
        "what": "c2_maps.py runs on sample tiles, each read once from the share and once from memory",
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "runs_dir": str(a.runs),
        "products": products,
        "runs": runs,
    }
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
