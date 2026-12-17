"""Copy the TESSERA or OlmoEarth sample shards (and the store metadata) of a shard plan
(plan_shards.py) from the network share that holds the full stores to the local disk, for
the C1 local build timing.

Refuses to start when the copy would leave less than --min-free-gb on the target disk or push
the local copies over --max-total-gb (everything under the Embeddings folder, AEF symlinks
not counted). Resume-safe: files already there with the source size are skipped; writes go to
'<name>.part' and are renamed. Writes '<store>/.c1_copy_done' (file list and bytes) at the end.

Usage: python3 copy_store.py --plan shard_plan_cells.json --product tessera --dest <Embeddings dir>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def local_bytes(root: Path) -> int:
    n = 0
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            if not os.path.islink(p):
                n += os.stat(p).st_size
    return n


def copy_one(src: Path, dst: Path) -> int:
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dst.stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--product", required=True, choices=["tessera", "olmo"])
    ap.add_argument("--dest", required=True, help="the local Embeddings folder")
    ap.add_argument("--min-free-gb", type=float, default=80)
    ap.add_argument("--max-total-gb", type=float, default=350)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())[a.product]
    src_root = Path(plan["store"])
    dest_root = Path(a.dest)
    dst = dest_root / src_root.name
    need = sum(s for _, s in plan["files"]) + plan["metadata_bytes"]
    have = local_bytes(dst) if dst.exists() else 0
    todo = need - have
    free = shutil.disk_usage(dest_root).free
    total_after = local_bytes(dest_root) + todo
    print(
        f"[{time.strftime('%T')}] {a.product}: {len(plan['files'])} shard files + "
        f"{len(plan['metadata'])} metadata files, {need / 1e9:.1f} GB ({todo / 1e9:.1f} GB to copy); "
        f"free {free / 1e9:.1f} GB; local copies after: {total_after / 1e9:.1f} GB",
        flush=True,
    )
    if free - todo < a.min_free_gb * 1e9:
        print(f"refused: would leave {(free - todo) / 1e9:.1f} GB < {a.min_free_gb} GB free")
        return 3
    if total_after > a.max_total_gb * 1e9:
        print(f"refused: local copies would reach {total_after / 1e9:.1f} GB > {a.max_total_gb} GB")
        return 3
    for m in plan["metadata"]:
        copy_one(src_root / m, dst / m)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(copy_one, src_root / rel, dst / rel) for rel, _ in plan["files"]]
        for i, f in enumerate(futs, 1):
            done += f.result()
            if i % 20 == 0 or i == len(futs):
                el = time.time() - t0
                print(
                    f"[{time.strftime('%T')}] {i}/{len(futs)} files, {done / 1e9:.1f} GB, "
                    f"{done / max(el, 1) / 1e6:.0f} MB/s",
                    flush=True,
                )
    (dst / ".c1_copy_done").write_text(
        json.dumps({"plan": a.plan, "files": len(plan["files"]), "bytes": need,
                    "finished": time.strftime("%F %T")})
    )  # fmt: skip
    print(f"[{time.strftime('%T')}] {a.product} copy done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
